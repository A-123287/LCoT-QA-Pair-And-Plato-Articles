import json
import os
import time
import json_repair
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from itertools import cycle
import threading

from config import keywords, DS_API_CONFIG, VOLC_API_CONFIG, XUNFEI_DS_API_CONFIG

# 定义生成关键词的 API 池
POOL_KW = DS_API_CONFIG + XUNFEI_DS_API_CONFIG
iter_kw = cycle(POOL_KW)
lock_kw = threading.Lock()

def get_client():
    with lock_kw:
        cfg = next(iter_kw)
    return OpenAI(api_key=cfg["key"], base_url=cfg["base"]), cfg["model"]

def expand_keywords_for_field(field, kws_list):
    """
    让 LLM 为某个领域的关键词列表生成搜索扩展词
    """
    client, model = get_client()
    
    # 构造 Prompt
    prompt = f"""
    你是一个专业的搜索引擎优化专家和领域学者。
    任务：为【{field}】领域的以下核心概念生成高质量的搜索扩展词。
    
    核心概念列表：
    {json.dumps(kws_list, ensure_ascii=False)}
    
    要求：
    1. 对列表中的每个概念，生成一个包含 5-10 个扩展词的列表。
    2. 扩展词应包含：中文同义词、标准的英文学术术语、常见的缩写或别名,关键词本身或者分词后结果或关键词中包含的专业术语，乃至有可能能搜出相关材料的名词都可以。
    3. 扩展词必须利于在数据库中进行模糊匹配（Recall）。
    4. 输出必须是严格的 JSON 格式，Key 是原概念，Value 是扩展词列表。
    
    输出示例(严格按照格式输出json)：
    {{
        "晶格畸变": ["晶格畸变", "晶格失配", "应变场", "姜-泰勒效应"],
        "能带理论": ["能带理论", "电子能带", "能带结构", "布洛赫定理"]
    }}
    
    请输出 JSON：
    """
    
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "你是一个严格输出 JSON 的助手。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=4096
        )
        content = response.choices[0].message.content
        return json_repair.loads(content)
    except Exception as e:
        print(f"领域 [{field}] 关键词扩展失败: {e}")
        # 失败时返回基础映射，避免程序崩溃
        return {k: [k] for k in kws_list}
    
def generate_search_keywords_map(output_file="keywords_for_search.json"):
    """
    主入口：并发生成所有领域的关键词映射并保存
    """
    if os.path.exists(output_file):
        print(f"发现现有的搜索关键词文件: {output_file}，将直接加载。")
        with open(output_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    print("未找到搜索关键词文件，开始调用 LLM 生成...")
    full_map = {}
    
    # 这里的 keywords 来自 config.py，是基础的 {field: [kw1, kw2...]}
    tasks = list(keywords.items())
    
    with ThreadPoolExecutor(max_workers=16) as executor:
        # 提交任务
        future_to_field = {
            executor.submit(expand_keywords_for_field, field, k_list): field 
            for field, k_list in tasks
        }
        
        for future in tqdm(as_completed(future_to_field), total=len(tasks), desc="生成关键词关联词列表"):
            field = future_to_field[future]
            try:
                expanded_dict = future.result()
                if expanded_dict:
                    full_map[field] = expanded_dict
            except Exception as e:
                print(f"处理领域 {field} 时出错: {e}")

    # 保存文件
    print(f"正在保存搜索关键词映射至 {output_file}...")
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(full_map, f, ensure_ascii=False, indent=4)
        
    return full_map