import json
SUBJECT = "Materials Science (材料物理)"
with open("fields and keywords.json", "r", encoding="utf-8") as f:
    data = json.load(f)
fields = data.get("fields", [])
keywords = data.get("keywords", {})

# api_key 已脱敏，请替换成自己的 API Key
DS_API_CONFIG = [
    {"key":"sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://api.siliconflow.cn/v1","model": "deepseek-ai/DeepSeek-V3"},
    {"key":"sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://api.siliconflow.cn/v1","model": "deepseek-ai/DeepSeek-V3"},
    {"key":"sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://api.siliconflow.cn/v1","model": "deepseek-ai/DeepSeek-V3"},
    {"key":"sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://api.siliconflow.cn/v1","model": "deepseek-ai/DeepSeek-V3"}
]
# api_key 已脱敏，请替换成自己的 API Key
VOLC_API_CONFIG = [
    {"key":"xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","base":"https://ark.cn-beijing.volces.com/api/v3","model":"ep-20260123132217-jfkhn"},
    {"key":"xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","base":"https://ark.cn-beijing.volces.com/api/v3","model":"ep-20260120175237-7sgwj"},
    {"key":"xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","base":"https://ark.cn-beijing.volces.com/api/v3","model":"ep-20260120171730-2t9hf"},
    {"key":"xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx","base":"https://ark.cn-beijing.volces.com/api/v3","model":"ep-20260120175124-h7d5b"}
]
# api_key 已脱敏，请替换成自己的 API Key
XUNFEI_DS_API_CONFIG = [
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"},
    {"key":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx:xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx","base":"https://maas-api.cn-huabei-1.xf-yun.com/v2","model":"xopdeepseekv32"}
    
]    