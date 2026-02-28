import re
from typing import Dict, List, Tuple
from BrainStormSearchEngine import flatten_terms

# 1. 预编译正则 (性能优化)
SIGNAL_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in [
        r"定义", r"假设", r"推导", r"由此", r"因此", r"可得", r"代入", r"边界条件",
        r"量纲", r"单位", r"守恒", r"定律", r"近似", r"验证", r"误差",
        r"reynolds|bragg|miller|wyckoff|structure factor|brillouin", 
        r"=|∇|∂|ℏ|pi|hkl|\(.*\)"
    ]
]
OPT_PATTERN = re.compile(r"\b[a-d]\b", re.IGNORECASE)

# 2. 基础工具函数
def _norm_text(s: str) -> str:
    if not s: return ""
    return re.sub(r"\s+", " ", str(s).lower())

def _fingerprint(item: dict) -> str:
    ins = _norm_text(item.get("instruction", ""))
    out = _norm_text(item.get("output", ""))[:300]
    return re.sub(r"\s+", "", ins + "||" + out)

def _simple_tokens(s: str) -> set:
    s = _norm_text(s)
    en = re.findall(r"[a-z0-9]+", s)
    zh = re.findall(r"[\u4e00-\u9fff]+", s)
    grams = []
    for seg in zh:
        if len(seg) <= 3:
            grams.append(seg)
        else:
            for n in (2, 3):
                for i in range(len(seg) - n + 1):
                    grams.append(seg[i:i+n])
    return set(en + grams)

def _jaccard(a: set, b: set) -> float:
    if not a or not b: return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

# 3. 核心打分函数
def score_item(item: dict, kw: str, search_terms: List[str], field_terms_flat: List[str]) -> float:
    text = _norm_text(item.get("instruction", "")) + " " + _norm_text(item.get("output", ""))
    
    # A) 关键词匹配
    kw_match = 0.0
    if kw and kw.lower() in text:
        kw_match = 1.0
    else:
        for t in flatten_terms(search_terms):
            if t and t.lower() in text:
                kw_match = 0.7
                break
    
    # B) 领域一致性
    hit = sum(1 for t in field_terms_flat if t and t.lower() in text)
    field_cons = min(hit / 5.0, 1.0)

    # C) 内容可用性
    use = 0.0
    for pat in SIGNAL_PATTERNS:
        if pat.search(text):
            use += 0.15
    ins = _norm_text(item.get("instruction", ""))
    if OPT_PATTERN.search(ins) and ("a." in ins or "a：" in ins):
        use += 0.10
    if "深度推导" in text or "step" in text:
        use += 0.20
    use = min(use, 1.0)

    # D) 长度分
    L = len(text)
    lb = 0.0 if L < 100 else (0.5 if L < 800 else 1.0)

    return 0.55 * kw_match + 0.20 * field_cons + 0.20 * use + 0.05 * lb

# 4. Top-K 主入口
def filter_index_db_topk(index_db: Dict, k: int, keywords_for_search: Dict, sim_threshold: float = 0.65) -> Dict:
    # 预计算领域词典
    field_terms_flat_map = {}
    for field, kw_map in keywords_for_search.items():
        terms = []
        for _kw, term_list in kw_map.items():
            terms.append(_kw)
            terms.extend(term_list or [])
        field_terms_flat_map[field] = list(set(t.lower() for t in flatten_terms(terms) if t))

    final_db = {f: {} for f in index_db}

    print(f"正在执行 Top-{k} 智能筛选 (Filter & Rank)...")

    for field, kw_map in index_db.items():
        flat_terms = field_terms_flat_map.get(field, [])
        for kw, items in kw_map.items():
            if not items:
                final_db[field][kw] = []
                continue
            
            # 数量少直接保留去重
            if len(items) <= k:
                seen = set()
                kept = []
                for it in items:
                    fp = _fingerprint(it)
                    if fp not in seen:
                        seen.add(fp)
                        kept.append(it)
                final_db[field][kw] = kept
                continue

            # 数量多则打分
            search_terms = keywords_for_search.get(field, {}).get(kw, [])
            scored = []
            seen = set()
            for it in items:
                fp = _fingerprint(it)
                if fp in seen: continue
                seen.add(fp)
                s = score_item(it, kw, search_terms, flat_terms)
                scored.append((s, it))
            
            scored.sort(key=lambda x: x[0], reverse=True)

            # 多样性选择
            selected, selected_tokens = [], []
            for s, it in scored:
                if len(selected) >= k: break
                tk = _simple_tokens(it.get("instruction", "") + it.get("output", ""))
                if any(_jaccard(tk, exist) > sim_threshold for exist in selected_tokens):
                    continue
                selected.append(it)
                selected_tokens.append(tk)
            
            # 补齐
            if len(selected) < k:
                sel_fps = {_fingerprint(x) for x in selected}
                for s, it in scored:
                    if len(selected) >= k: break
                    if _fingerprint(it) not in sel_fps:
                        selected.append(it)
            
            final_db[field][kw] = selected
            
    return final_db