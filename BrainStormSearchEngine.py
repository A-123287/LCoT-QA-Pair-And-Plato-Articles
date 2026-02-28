import json
import time
import re
import os
from openai import OpenAI
from config import SUBJECT,keywords
from Socrates import Problems

INPUT_FILE = "LCoT_QA_Pair.jsonl"
OUTPUT_FILE = "knowledge_index.json"

def flatten_terms(data):
    """
    递归生成器：能够把任意层级的列表展开，只产出字符串。
    例如：["A", ["B", "C"], "D"] -> 依次产出 "A", "B", "C", "D"
    """
    if isinstance(data, list):
        for item in data:
            yield from flatten_terms(item)
    elif isinstance(data, str):
        yield data
    # 其他类型（如数字、None）直接忽略，不产出

def gen_dict_by_keyword(keywords:dict) -> dict:
    result = {}
    for field,keyword_list in keywords.items():
        for kw in keyword_list:
            result.setdefault(kw, []).append(field)
    return result

def build_inverted_index(keywords_for_search:dict) -> dict:
    # 初始化索引结构
    # 结构： index_db[领域][关键词] = [题目列表]
    index_db = {field: {kw: [] for kw in kws} for field, kws in keywords.items()}
    if not os.path.exists(INPUT_FILE):
        print(f"错误：找不到文件 {INPUT_FILE}")
        return
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                content = (item.get('instruction', '') + str(item.get('output', ''))).lower()
                for field, keywords_map in keywords_for_search.items():
                    for kw, search_terms in keywords_map.items():
                        # 使用 flatten_terms 自动把列表、嵌套列表都变成一个个字符串
                        # 既解决了 AttributeError，又没丢失数据
                        for term in flatten_terms(search_terms):
                            
                            # 双重保险：虽然 flatten_terms 只产出字符串，但为了代码健壮性再次检查
                            if not term or not isinstance(term, str):
                                continue

                            if term.lower() in content:
                                # 使用 setdefault 解决 KeyError
                                index_db[field].setdefault(kw, []).append(item)
                                break # 命中当前 kw 的任意一个词（不管是哪一层的）就停止，防止重复
            except json.JSONDecodeError:
                print("警告：遇到无法解析的行，已跳过。")
                continue
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(index_db, f, ensure_ascii=False, indent=2)
    
    return index_db

