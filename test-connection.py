# import requests
# print(requests.get("https://huggingface.co").status_code)

# import requests
# response = requests.get(
#     "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor/hotels/search",
#     params={"query": "Chengdu"},
#     headers={"API-Key": "ok_d90e7767915e6f2fe5025b603ecd2404"}
# )
# print(response.json())
#
#
# api_key = "ok_d90e7767915e6f2fe5025b603ecd2404"
# base_url = "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor"
# import requests
# response = requests.get(
#     "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor/hotels/detail",
#     params={"query": "3387661"},
#     headers={"API-Key": "ok_d90e7767915e6f2fe5025b603ecd2404"}
# )
# print(response.json())

import requests
response = requests.get(
    "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor/hotels/list",
    params={"query": "a", "page": "1"},
    headers={"API-Key": "ok_d90e7767915e6f2fe5025b603ecd2404"}
)
print(response.json())

# import requests
# response = requests.get(
#     "https://tripadvisor-scraper-api.omkar.cloud/tripadvisor/attractions/list",
#     params={"query": "Shanghai", "establishment_types": "attractions"},
#     headers={"API-Key": "ok_d90e7767915e6f2fe5025b603ecd2404"}
# )
# print(response.json())
