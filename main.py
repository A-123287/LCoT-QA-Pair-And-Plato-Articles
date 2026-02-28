import json
import os
import threading
import time
from itertools import cycle
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm
from config import SUBJECT,fields,keywords,DS_API_CONFIG,VOLC_API_CONFIG,XUNFEI_DS_API_CONFIG
from KeywordGenerator import generate_search_keywords_map
from Socrates import gen_problems,solv_problems,validate_agent
from BrainStormSearchEngine import build_inverted_index
from ranker import filter_index_db_topk
from Plato import Plato

POOL_GEN = DS_API_CONFIG + XUNFEI_DS_API_CONFIG
POOL_SOLV = VOLC_API_CONFIG + DS_API_CONFIG + XUNFEI_DS_API_CONFIG
POOL_JUDGE = DS_API_CONFIG + XUNFEI_DS_API_CONFIG
POOL_PLATO = DS_API_CONFIG + VOLC_API_CONFIG + XUNFEI_DS_API_CONFIG
# 创建无限轮询器
iter_gen = cycle(POOL_GEN)
iter_solv = cycle(POOL_SOLV)   
iter_judge = cycle(POOL_JUDGE)
iter_plato = cycle(POOL_PLATO)
# 给每个迭代器配一把锁，防止多线程同时抢同一个 Key 导致混乱
lock_gen = threading.Lock()
lock_solv = threading.Lock()
lock_judge = threading.Lock()
lock_plato = threading.Lock()
# 文件写锁
file_lock = threading.Lock()
# 设置并行参数
MAX_WORKERS_SOCRATES = 32
MAX_WORKERS_PLATO = 48
BATCH_SIZE = 4
TARGET_PER_FIELD = 200
# 设置文件路径
SEARCH_KEYWORDS_FILE = "keywords_for_search.json"
INPUT_QA_FILE = "LCoT_QA_Pair.jsonl" # QA数据路径
RAW_INDEX_FILE = "knowledge_index_raw.json"      # 中间产物：全量倒排索引
REFINED_INDEX_FILE = "knowledge_index_refined.json" # 最终产物：Top-K 筛选后的索引 (可以直接加载这个)
PLATO_OUTPUT_JSONL = "Plato_Training_Data.jsonl" # Plato 文章数据(jsonl格式)
OUTPUT_DIR = "Plato_Articles"                    # 文章保存目录(md格式)

# 【熔断器】如果一个 field 尝试了 3倍 batch 还没凑够，就放弃它，防止死循环
MAX_ATTEMPTS_PER_FIELD = 3 * TARGET_PER_FIELD // BATCH_SIZE

# 核心工具函数
# 线程安全的获取 Client 函数
def get_client(pool_iterator, lock):
    with lock: # 必须先排队拿号
        cfg = next(pool_iterator)
    client = OpenAI(api_key=cfg["key"], base_url=cfg["base"])
    return client, cfg["model"]

# 单个线程的工作流
def worker_task_socrates(field):
    # 1. 生成 (Socrates)
    client_gen, model_gen = get_client(iter_gen, lock_gen)
    prob_list = gen_problems(client_gen, model_gen, SUBJECT, field, BATCH_SIZE)
    if not prob_list: return []

    # 2. 求解 (Solver)
    client_solv, model_solv = get_client(iter_solv, lock_solv)
    solv_list = solv_problems(client_solv, model_solv, SUBJECT, field, prob_list)
    if not solv_list: return []

    # 3. 验证 (Judge)
    client_val, model_val = get_client(iter_judge, lock_judge)
    valid_items = validate_agent(client_val, model_val, prob_list, solv_list)
    
    return valid_items

def worker_task_plato(field,keyword,materials):
    # 检查断点 (基于 JSONL 文件，防止重复写入训练集)
    # 这里我们做一个简单的内存检查可能不够，严谨的话应该扫描一遍 JSONL
    # 但为了性能，我们暂时检查 MD 文件是否存在作为已完成的标志
    safe_field = field.replace('/', '_').replace('\\', '_')
    safe_kw = keyword.replace('/', '_').replace('\\', '_')
    md_dir = os.path.join(OUTPUT_DIR, safe_field)
    os.makedirs(md_dir, exist_ok=True)
    md_path = os.path.join(md_dir, f"{safe_kw}.md")

    if os.path.exists(md_path) and os.path.getsize(md_path) > 100:
        return "SKIP"

    client,model = get_client(iter_plato, lock_plato)
    
    try:
        response_data = Plato(client, model, field, keyword, materials)
        article_content = ""
        if isinstance(response_data, dict):
            article_content = response_data.get("article", str(response_data))
        else:
            article_content = str(response_data)
        # 保存为md文件
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(article_content)
        # 返回json格式
        train_item = {
                "instruction": f"请以《玻尔百科》的风格，为【{field}】领域下的【{keyword}】撰写一篇深度科普文章。",
                "input": "", # 如果需要把 materials 放进去作为 Context，可以在这里放
                "output": article_content,
                "meta": {
                    "subject": SUBJECT,
                    "field": field,
                    "keyword": keyword,
                    "source": "Synthetic_Plato"
                }
            }
        return train_item
    except Exception as e:
        return f"FAIL: {str(e)}"
 
# 调用苏格拉底智能体生成LCoT QA pairs    
def run_socrates_phase():
        # 断点续传
    done_fields_count = {}
    if os.path.exists(INPUT_QA_FILE):
        print(f"正在扫描历史进度...")
        with open(INPUT_QA_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    f_name = data.get("meta", {}).get("field", "unknown")
                    done_fields_count[f_name] = done_fields_count.get(f_name, 0) + 1
                except: pass
    
    # 计算任务缺口
    tasks = []
    for f in fields:
        current_valid = done_fields_count.get(f, 0)
        missing = TARGET_PER_FIELD - current_valid
        
        if missing > 0:
            # 计算还需要跑几轮 batch
            needed_batches = (missing + BATCH_SIZE - 1) // BATCH_SIZE
            
            # 【熔断机制】如果需要的轮数超过上限，强制截断
            if needed_batches > MAX_ATTEMPTS_PER_FIELD:
                needed_batches = MAX_ATTEMPTS_PER_FIELD
                print(f"  - [{f}] 警告：缺口较大，限制尝试 {needed_batches} 轮")
            
            if needed_batches > 0:
                tasks.extend([f] * needed_batches)
                print(f"  - [{f}] 现有 {current_valid} -> 补 {needed_batches} 轮")
        else:
            print(f"  - [{f}]已达标")
            
    if not tasks:
        print("所有任务已完成！")
        exit()
        
    print(f"\n启动并发 | 任务数: {len(tasks)} | 线程数: {MAX_WORKERS_SOCRATES}")
        
    # 多线程并发
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_SOCRATES) as executor:
        futures = {executor.submit(worker_task_socrates, f): f for f in tasks}
        
        for future in tqdm(as_completed(futures), total=len(tasks), desc="Processing"):
            try:
                valid_data = future.result()
                if valid_data:
                    # 【关键点】实时落盘，加锁防止乱码
                    with file_lock: 
                        with open(INPUT_QA_FILE, "a", encoding="utf-8") as f:
                            for item in valid_data:
                                json_data = item.to_dict()
                                f.write(json.dumps(json_data, ensure_ascii=False) + "\n")
            except Exception:
                print("线程执行出错，已跳过该任务。")
                pass # 忽略单个线程的报错，保持主程运行

    print(f"\n全部完成。数据已保存至 {INPUT_QA_FILE}")
    
# 建立索引与 Top-K 筛选 (懒加载机制)
def run_indexing_phase(keywords_for_search):
    # 检查是否有成品索引 (Refined)
    if os.path.exists(REFINED_INDEX_FILE):
        print(f"[Cache] 发现精选索引 {REFINED_INDEX_FILE}，直接加载...")
        try:
            with open(REFINED_INDEX_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            print("索引文件损坏，重新构建...")

    # 检查是否有原始索引 (Raw)
    raw_data = {}
    if os.path.exists(RAW_INDEX_FILE):
        print(f"[Cache] 加载原始索引 {RAW_INDEX_FILE}...")
        with open(RAW_INDEX_FILE, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    else:
        # 从 QA 文件构建
        print(f"[Build] 正在扫描 QA 文件构建索引...")
        if not os.path.exists(INPUT_QA_FILE):
            print("❌ 错误：找不到 QA 数据文件，无法继续。")
            return None
        
        # 调用 BrainStormSearchEngine
        raw_data = build_inverted_index(keywords_for_search) 
        
        # 保存原始索引
        if raw_data:
            with open(RAW_INDEX_FILE, "w", encoding="utf-8") as f:
                json.dump(raw_data, f, ensure_ascii=False, indent=2)

    if not raw_data:
        print("索引构建失败（可能源数据为空）。")
        return None

    # 4. 执行筛选 (Ranker)
    print("[Rank] 执行 Top-K 筛选...")
    refined_data = filter_index_db_topk(
        index_db = raw_data,
        k = 20, 
        keywords_for_search = keywords_for_search,
        sim_threshold = 0.65
    )

    # 5. 保存成品
    print(f"[Save] 保存精选索引至 {REFINED_INDEX_FILE}")
    with open(REFINED_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(refined_data, f, ensure_ascii=False, indent=2)
    
    return refined_data     

# 柏拉图并发写作
def run_plato_phase(index_data):
    if not index_data: return
    # 准备任务
    plato_tasks = []
    for field, kw_map in index_data.items():
        for keyword, materials in kw_map.items():
            if not materials: continue
            plato_tasks.append((field, keyword, materials))
    print(f"任务数: {len(plato_tasks)} | 线程数: {MAX_WORKERS_PLATO}")
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # 多线程并发
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_PLATO) as executor:
        futures = {
            executor.submit(worker_task_plato, f, k, m): k 
            for f, k, m in plato_tasks
        }
        
        pbar = tqdm(as_completed(futures), total=len(plato_tasks), desc="Writing")
        
        for future in pbar:
            kw = futures[future]
            try:
                result = future.result()
                
                if isinstance(result, dict): # 成功返回了训练数据对象
                    # 实时写入 JSONL 训练文件
                    with file_lock:
                        with open(PLATO_OUTPUT_JSONL, "a", encoding="utf-8") as f:
                            f.write(json.dumps(result, ensure_ascii=False) + "\n")
                elif result == "SKIP":
                    pass
                elif isinstance(result, str) and result.startswith("FAIL"):
                    pbar.write(f"❌ {kw}: {result}")
            except Exception as e:
                pbar.write(f"Error {kw}: {e}")
    print(f"\n流程结束！")

if __name__ == "__main__":
    keywords_for_search = generate_search_keywords_map(SEARCH_KEYWORDS_FILE)
    run_socrates_phase()
    index_data = run_indexing_phase(keywords_for_search)
    run_plato_phase(index_data)

