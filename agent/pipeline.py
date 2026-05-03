import os
import re
from typing import Any, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from agent.planner import Planner
from agent.executor import Executor
from agent.prompt_builder import PromptBuilder

# ✅ 直接复用你项目里已经存在的 API 函数
from main import get_exchange_rate, get_and_display_weather


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class AgentPipeline:
    """
    Final pipeline:
    1. Planner: parse user request -> plan_spec
    2. API grounding:
       - Frankfurter -> budget_cny_cap
       - OpenWeather -> weather_summary
    3. Executor: use grounded budget/constraints to build candidate pools + daily plan
    4. PromptBuilder: build detailed grounded prompt
    5. Generate with base / lora
    """

    def __init__(
        self,
        base_model_dir: str = "base_model/travel-lora-qwen2.5-3b",
        adapter_dir: str = "outputs/travel-lora-qwen2.5-3b-adapter",
        load_base: bool = False,
        load_lora: bool = True,
    ) -> None:
        self.base_model_dir = os.path.join(
            PROJECT_ROOT, "base_model", "travel-lora-qwen2.5-3b"
        )

        self.adapter_dir = os.path.join(
            PROJECT_ROOT, "outputs", "travel-lora-qwen2.5-3b-adapter"
        )

        self.planner = Planner()
        self.executor = Executor()
        self.prompt_builder = PromptBuilder()

        self.tokenizer = None
        self.base_model = None
        self.lora_model = None

        self.use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if self.use_bf16 else torch.float16,
        )

        self._load_tokenizer()

        if load_base:
            self._load_base_model()

        if load_lora:
            self._load_lora_model()

    # =========================================================
    # Model loading
    # =========================================================
    def _load_tokenizer(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_dir,
            use_fast=True,
            local_files_only=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _load_base_model(self) -> None:
        if self.base_model is not None:
            return

        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_dir,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
        )
        self.base_model.eval()

    def _load_lora_model(self) -> None:
        if self.lora_model is not None:
            return

        lora_base = AutoModelForCausalLM.from_pretrained(
            self.base_model_dir,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
            local_files_only=True,
        )

        self.lora_model = PeftModel.from_pretrained(
            lora_base,
            self.adapter_dir,
            local_files_only=True,
        )
        self.lora_model.eval()

    # =========================================================
    # Generation helpers
    # =========================================================
    def parse_duration_from_prompt(self, prompt: str) -> int:
        m = re.search(r"Duration \(days\):\s*(\d+)", prompt, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))
        return 0

    def get_max_new_tokens(self, prompt: str) -> int:
        days = self.parse_duration_from_prompt(prompt)

        if days <= 2:
            return 700
        elif days == 3:
            return 950
        elif days == 4:
            return 1200
        else:
            return 1450

    def generate(self, model, prompt: str, model_name: str = "LORA") -> str:
        max_new_tokens = self.get_max_new_tokens(prompt)
        print(f"[{model_name}] generating... max_new_tokens={max_new_tokens}", flush=True)

        inputs = self.tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        if text.startswith(prompt):
            text = text[len(prompt):].strip()

        return text.strip()

    # =========================================================
    # API helpers
    # =========================================================
    def _parse_rate_text_to_float(self, rate_text: str) -> Optional[float]:
        """
        main.py 的 get_exchange_rate(...) 返回类似:
        '1 USD = 7.2 CNY'
        这里解析出 7.2
        """
        if not rate_text:
            return None

        m = re.search(r"=\s*([0-9]+(?:\.[0-9]+)?)", str(rate_text))
        if not m:
            return None

        try:
            return float(m.group(1))
        except Exception:
            return None

    def _inject_budget_grounding(self, plan_spec: Dict[str, Any]) -> None:
        """
        用 Frankfurter API 的结果，得到真实的 budget_cny_cap。
        然后再反推更适合 executor 使用的 budget_level / budget bucket。
        """
        amount = plan_spec.get("raw_budget_amount")
        currency = (plan_spec.get("raw_budget_currency") or "CNY").upper()

        # 1) 真实 CNY cap
        if amount is None:
            # 没有数字预算时，按已有 bucket 做兜底
            bucket = plan_spec.get("budget", "$800")
            if bucket == "$300":
                budget_cny_cap = 300.0
            elif bucket == "$500":
                budget_cny_cap = 500.0
            elif bucket == "$800":
                budget_cny_cap = 800.0
            else:
                budget_cny_cap = 1200.0
        elif currency == "CNY":
            budget_cny_cap = float(amount)
        else:
            rate_text = get_exchange_rate(currency, "CNY", quiet=True)
            rate = self._parse_rate_text_to_float(rate_text)
            if rate is not None:
                budget_cny_cap = float(amount) * rate
            else:
                # API 失败 fallback
                budget_cny_cap = float(amount)

        plan_spec["budget_cny_cap"] = round(float(budget_cny_cap), 2)

        # 2) 用真实 CNY budget 反推 executor 用的 budget_level
        plan_spec["budget_level"] = self._derive_budget_level_from_cny_cap(
            city=plan_spec["city"],
            budget_cny_cap=plan_spec["budget_cny_cap"],
        )

        # 3) 同时更新 prompt bucket，让 prompt 头部预算更贴近真实预算
        plan_spec["budget"] = self._derive_budget_bucket_from_cny_cap(
            city=plan_spec["city"],
            budget_cny_cap=plan_spec["budget_cny_cap"],
        )

    def _derive_budget_level_from_cny_cap(self, city: str, budget_cny_cap: float) -> str:
        """
        真正给 executor 用的 budget_level。
        不再用 planner 里的粗略推断，而是用 API 归一化后的真实预算。
        """
        if city in {"Beijing", "Shanghai"}:
            if budget_cny_cap <= 500:
                return "low"
            if budget_cny_cap <= 1200:
                return "mid"
            return "high"

        # Chengdu
        if budget_cny_cap <= 400:
            return "low"
        if budget_cny_cap <= 1000:
            return "mid"
        return "high"

    def _derive_budget_bucket_from_cny_cap(self, city: str, budget_cny_cap: float) -> str:
        """
        给 prompt 头部用，继续贴近训练桶。
        """
        if city in {"Beijing", "Shanghai"}:
            if budget_cny_cap <= 400:
                return "$300"
            if budget_cny_cap <= 700:
                return "$500"
            if budget_cny_cap <= 1400:
                return "$800"
            return "$1200"

        # Chengdu
        if budget_cny_cap <= 300:
            return "$300"
        if budget_cny_cap <= 600:
            return "$500"
        if budget_cny_cap <= 1200:
            return "$800"
        return "$1200"

    def _get_weather_summary(self, city: str) -> Optional[str]:
        try:
            weather_text = get_and_display_weather(city, quiet=True)
            if not weather_text:
                return None

            weather_text = str(weather_text).strip()

            # 关键：把错误文本挡掉，不要污染 prompt
            lowered = weather_text.lower()
            bad_markers = [
                "could not fetch weather",
                "weather data error",
                "httpconnectionpool",
                "proxyerror",
                "connection error",
                "max retries exceeded",
            ]
            if any(marker in lowered for marker in bad_markers):
                return None

            return weather_text
        except Exception:
            return None

    # =========================================================
    # Main pipeline
    # =========================================================
    def run(self, user_input: str, mode: str = "lora") -> Dict[str, Any]:
        # 1. planner
        plan_spec = self.planner.parse_user_request(user_input)
        self._validate_plan_spec(plan_spec)

        # 2. API grounding
        self._inject_budget_grounding(plan_spec)
        weather_summary = self._get_weather_summary(plan_spec["city"])

        # 3. executor
        execution_result = self.executor.execute_plan(plan_spec)

        # 4. inject shared fields for prompt builder
        execution_result["plan_spec"] = plan_spec
        execution_result["weather_summary"] = weather_summary

        # 5. prompt builder
        prompt = self.prompt_builder.build_prompt(execution_result)

        # 6. generation
        mode = mode.strip().lower()
        final_text: Optional[str] = None

        if mode == "lora":
            if self.lora_model is None:
                self._load_lora_model()
            final_text = self.generate(self.lora_model, prompt, model_name="LORA")

        elif mode == "base":
            if self.base_model is None:
                self._load_base_model()
            final_text = self.generate(self.base_model, prompt, model_name="BASE")

        elif mode in {"agent_only", "ground_only", "no_model"}:
            final_text = ""

        else:
            raise ValueError("mode must be 'lora', 'base', or 'agent_only'")

        return {
            "plan_spec": plan_spec,
            "execution_result": execution_result,
            "prompt": prompt,
            "final_text": final_text,
            "mode": mode,
        }

    # =========================================================
    # Validation
    # =========================================================
    def _validate_plan_spec(self, plan_spec: Dict[str, Any]) -> None:
        if not plan_spec.get("city"):
            raise ValueError("City could not be parsed from user input.")
        if not plan_spec.get("days"):
            raise ValueError("Days could not be parsed from user input.")
        if int(plan_spec["days"]) <= 0:
            raise ValueError("Days must be a positive integer.")
        if not plan_spec.get("budget"):
            raise ValueError("Budget could not be parsed from user input.")
        if not plan_spec.get("interests"):
            raise ValueError("At least one interest is required.")

    # =========================================================
    # Debug summary
    # =========================================================
    def summarize_execution_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        execution_result = result["execution_result"]
        daily_plan = execution_result.get("daily_plan", [])
        budget_summary = execution_result.get("budget_summary", {})

        return {
            "city": result["plan_spec"].get("city"),
            "days": result["plan_spec"].get("days"),
            "traveler_type": result["plan_spec"].get("traveler_type"),
            "interests": result["plan_spec"].get("interests"),
            "constraints": result["plan_spec"].get("constraints"),
            "budget": result["plan_spec"].get("budget"),
            "budget_level": result["plan_spec"].get("budget_level"),
            "budget_cny_cap": result["plan_spec"].get("budget_cny_cap"),
            "weather_summary_exists": bool(execution_result.get("weather_summary")),
            "selected_hotels_count": len(execution_result.get("selected_hotels", [])),
            "selected_attractions_count": len(execution_result.get("selected_attractions", [])),
            "selected_restaurants_count": len(execution_result.get("selected_restaurants", [])),
            "daily_plan_days": len(daily_plan),
            "estimated_total_cost": budget_summary.get("total_cost"),
            "estimated_daily_cost": budget_summary.get("estimated_daily_cost"),
        }


if __name__ == "__main__":
    pipeline = AgentPipeline(load_base=False, load_lora=True)

    test_user_input = (
        "Plan a 3-day Beijing trip for a solo traveler. "
        "Budget 800 CNY. Interests: culture and food. "
        "Use public transport and avoid crowded places."
    )

    result = pipeline.run(
        test_user_input,
        mode="lora",
    )

    print("\n=== PLAN SPEC ===")
    print(result["plan_spec"])

    print("\n=== EXECUTION SUMMARY ===")
    print(pipeline.summarize_execution_result(result))

    print("\n=== PROMPT ===")
    print(result["prompt"])

    print("\n=== FINAL OUTPUT ===")
    print(result["final_text"])