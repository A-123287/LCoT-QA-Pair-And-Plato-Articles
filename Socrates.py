import json
import time
import re
import uuid
import json_repair
from openai import OpenAI
from config import SUBJECT

class Problems:
    def __init__(self,task_id:int,ques:str, Answer_type:str,solu:str,ans:str,field:str):
        self.task_id = task_id
        self.ques = ques
        self.Answer_type = Answer_type
        self.solu = solu
        self.ans = ans   
        self.field = field
    def to_dict(self):
        return {
            "instruction": self.ques,
            "input": "",
            "output": f"【深度推导】\n{self.solu}\n\n【答案总结】\n{self.ans}",
            "meta": {
                "task_id": self.task_id,
                "type": self.Answer_type,
                "field": self.field
            }
        }    
def gen_problems(client:OpenAI,model_name:str,subject:str,field:str,count:int,edu_level:str = "Advanced_undergraduate") -> list:
    prob_list = []
    prompt = f"""
        你是一个负责构建“可验证长推理链（LCoT）问答数据集”的 Socrates Agent。
        你的任务是在【{subject}】学科下的【{field}】子领域生成 {count} 道高质量问题，并为每道题给出严谨的分步解答（solu）与最终答案（ans）。
        输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于后续处理。
        注意：请不要缺失字段，千万不要缺失字段，谢谢！

        ========================
        一、问题类型（两类各占约50%）
        ========================
        你生成的问题必须严格落在以下两类之一，并且两类数量尽量接近 1:1（允许±1）。

        A. 第一性原理推导题（Reductionist / What & Why）
        - 从第一性原理、基本定律、核心定义、对称性与边界条件出发推导结论或解释机制。
        - 强调“为什么成立”“一步一步怎么推出来”，必须能得到唯一的可验证结论。

        英文参考示例（仅参考结构，不要照抄，输出必须中文）：
        - Explain the physical significance of the two constants of motion, energy and angular momentum, in determining the trajectory of a body under a central force.
        - Derive the semiclassical equations of motion for a Bloch wavepacket in an external electric field, starting from a Lagrangian with Berry connection.

        B. 第一性原理应用题（Application / How）
        - 把理论落到实验/工程/测量情境：用可观测量反推材料参数或机制判断。
        - 强调“怎么用”“怎么做”“如何验证”，必须能得到唯一的可验证结论。

        英文参考示例（仅参考结构，不要照抄，输出必须中文）：
        - Use a simple pendulum of known length to determine g on a hypothetical planet, given its measured period.
        - Explain how a Cherenkov detector can be used to distinguish between two particles of different mass but the same high momentum.

        ========================
        二、答案端点可验证原则（强约束）
        ========================
        为降低幻觉并便于后续校验，每道题必须具备“客观可核验”的最终答案端点：
        - 数值计算（含单位）、符号/表达式结论、可运行代码输出、或选择题。
        - 禁止纯开放讨论（如“谈谈前景”“主观评价”）；除非必要，才使用 short_text。

        每道题必须标注 Answer_type，只能取以下之一：
        1) "multiple_choice"：题目里面必须给出 A-D 四个选项及其内容，写在ques里面；ans 输出正确选项字母（如 "B"）。
        2) "calculation"：ans 输出最终数值 + SI单位（如 "6.0e-6 m"）；solu 给出关键推导步骤、代入、单位/量纲检查（如适用）。统一保留三位有效数字。
        3) "code"：solu 中包含一段可运行的简短 Python 代码（不依赖外网），用于计算/验证结果；ans 给出代码最终输出或关键结果。
        4) "short_text"：仅用于必要概念题；ans 必须是一句可判定结论，避免发散。

        ========================
        三、输出字段必须符合“论文式 Problem 对象定义”（强制）
        ========================
        你输出的每个问题都必须包含并仅包含以下字段（字段名必须完全一致）：
        - ques（字符串）：问题或问题的文本陈述（中文）。
        - Answer_type（字符串）：答案的预期格式（"multiple_choice"/"calculation"/"code"/"short_text"）。
        - solu（字符串）：由你推导出的详细分步解决方案或推理过程（教学式、条理清晰）。
        - ans（字符串）：从 solu 中提取的简洁最终答案（用于最终比对）。

        ========================
        四、质量门槛与去水要求（强约束）
        ========================
        - 难度定位：{edu_level}，避免过于基础的“背定义题”。
        - 每题必须具体、条件充分、无歧义；数值题必须给足必要参数（含单位）。
        - 推理必须服务于可核验结论，避免纯堆术语或纯长篇科普。
        - 题目中如涉及材料参数，数值应在合理量级（避免明显离谱）。

        ========================
        五、难度与第一性原理链条约束（强制）
        ========================
        你生成的问题必须体现“第一性原理链条”，且不能只剩代入计算。

        1) 每道题必须体现至少一种第一性原理链条来源：
        - 从基本方程推导（如薛定谔方程、波动方程、扩散方程、漂移-扩散方程、能量泛函、守恒律等）
        - 从定义推出结论（如态密度、能带、应力应变、缺陷形成能、化学势、费米能级等）
        - 从边界条件/对称性出发推导结果（如周期性边界、晶格对称、选择定则等）

        2) “可验证端点”必须存在，但推导过程不能退化成一行代公式：
        - calculation：solu 至少包含 2 个推导/变形步骤后再代入数值
        - multiple_choice：必须能排除 3 个干扰项（干扰项要合理、非弱智选项）
        - code：必须通过代码计算/验证一个非平凡结果（不能是一行 print 常数）

        3) 尽量引入“多条件约束/多步推理”，例如：
        - 给出实验测量量 -> 反推出材料参数
        - 两个效应叠加 -> 判断主导项并给出数量级判据
        - 参数改变 -> 推出趋势/比例关系（同时给出一个数值例子）

        4) 每题必须避免歧义：
        - 所有符号必须定义
        - 数值必须给全（含单位）
        - 输出必须唯一，不允许“视情况而定”

        ========================
        六、严格输出格式：只输出 JSON（非常重要）
        ========================
        只输出一个 JSON 对象，包含 items 列表，长度为 {count}。
        - 不要输出任何额外文字、不要用 markdown 代码块、不要输出注释。
        - 输出必须以 "{" 开头，以 "}" 结尾，中间不允许出现 ``` 等多余符号。
        - solu 必须是可读的分步推导/解题过程，不要输出任何政策/免责声明。

        JSON 结构如下（严格遵循，字段名必须完全一致，不许添加或缩减字段）：
        {{
        "items": [
            {{
            "ques": "...",
            "Answer_type": "calculation",
            "solu": "...",
            "ans": "..."
            }}
        ]
        }}
        注意：出的题目难度高，有深度，思维量大，推理链长，能体现材料物理各领域知识串联性，是加分项！！！
        现在开始生成。
        """
    try:
        response = client.chat.completions.create(
            model = model_name,
            messages = [{"role":"system","content":"你是一个严格遵循 JSON 格式输出的科学专家。输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于后续处理。"},
                        {"role":"user","content":prompt}],
            temperature = 1.0,
            max_tokens = min(2000 * count, 8192),
        )
        raw_content = response.choices[0].message.content
        # 尝试用 json_repair 自动修复并解析
        try:
            # json_repair 极其强大，它会自动处理 Markdown、未转义的换行、缺少的括号
            data = json_repair.loads(raw_content)
        except Exception as e:
            print(f"json_repair 也救不回来，放弃此条: {e}")
            return []
        # 2.对AI未按要求返回的数据进行修复
        items = []
        if isinstance(data, dict):
            # 情况A: 标准结构 {"items": [...]}
            if "items" in data and isinstance(data["items"], list):
                items = data["items"]
            # 情况B: 单个对象 {...}，没有 items 包裹
            else:
                items = [data]
        elif isinstance(data, list):
            # 情况C: 直接是个列表 [...]
            items = data    
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                # 使用 UUID 防止多线程 ID 冲突
                unique_id = uuid.uuid4().hex
                # 防止多选题没选项
                q_text = item["ques"]
                a_type = item["Answer_type"]
                if a_type == "multiple_choice":
                    # 简单检查是否包含 A. B. 
                    if not (re.search(r"A\.", q_text) and re.search(r"B\.", q_text)):
                        continue
                prob = Problems(
                    task_id = unique_id,
                    ques = item["ques"],
                    Answer_type = item["Answer_type"],
                    solu = item["solu"],
                    ans = item["ans"],
                    field = field
                )
                prob_list.append(prob)
            except KeyError as ke:
                print(f"题目字段缺失，跳过该题：{ke}")
    except Exception as e:
        print(f"为子领域【{field}】生成题目时出错：{e}")
        time.sleep(1)
    return prob_list

def solv_problems(client:OpenAI,model_name:str,subject:str,field:str,prob_list:list,edu_level:str = "PhD_Candidate") -> list:
    solv_list = []
    problems_payload = [{"task_id": prob.task_id,"ques": prob.ques,"Answer_type": prob.Answer_type} for prob in prob_list]
    problems_json = json.dumps(problems_payload,ensure_ascii=False,indent=4)
    prompt = f"""
        你是一个负责“独立求解 LCoT 问题集”的 Problem Solver Agent。
        你的任务是：对输入的每一道题，独立推导解答，生成可验证的分步解答（solu）与最终答案（ans）。
        你必须严格遵循输出格式，输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于与另一模型的答案进行交叉验证。

        ========================
        一、学科与领域
        ========================
        学科：{subject}
        子领域：{field}

        ========================
        二、输入题目（你必须逐题求解）
        ========================
        下面给出一个 problems 列表，每个对象至少包含：
        - task_id
        - ques
        - Answer_type

        你必须对每个对象补全：
        - solu（分步推导）
        - ans（最终答案）

        输入如下（JSON）：
        {problems_json}

        ========================
        三、解题要求（强约束）
        ========================
        1) 你必须“独立求解”，不要复述题目，不要抄写输入，不要省略关键推导。
        2) solu 必须是清晰的分步推导/计算过程，具有教学可读性（可读、可复核、可复现）。
        3) 你的最终答案必须可验证：数值题给出单位与量纲一致性；选择题必须能推出唯一选项。
        4) 禁止输出任何免责声明、政策说明、或“无法展示推理”等内容。

        ========================
        四、ans 字段格式要求（必须严格遵守）
        ========================
        根据 Answer_type 的不同，ans 必须严格按以下格式输出：

        (1) Answer_type = "multiple_choice"
        - ques 中必须包含 A-D 四个选项及其内容
        - ans 只能输出一个大写字母："A" 或 "B" 或 "C" 或 "D"
        - 不允许输出任何多余字符或解释

        (2) Answer_type = "calculation"
        - ans 必须输出：最终数值 + SI单位
        - 格式示例："6.0e-6 m"、"1.25 J/mol"、"300 K"
        - 统一保留三位有效数字（建议）
        - 不要在 ans 里写推导过程

        (3) Answer_type = "code"
        - solu 中必须给出一段可运行的简短 Python 代码（不依赖外网）
        - ans 只输出代码最终的关键输出结果（不要贴代码）

        (4) Answer_type = "short_text"
        - ans 必须是一句可判定结论（尽量短，不超过 50 字）
        - 避免“可能/大概/视情况而定”的发散描述

        ========================
        五、严格输出格式：只输出 JSON（非常重要，字段名必须完全一致，严格遵循，不许添加或缩减字段）
        ========================
        你只能输出一个 JSON 对象，包含 items 列表。
        items 的每个对象必须包含并仅包含以下字段（字段名必须完全一致）：
        - task_id（整数）
        - ques（字符串）
        - Answer_type（字符串）
        - solu（字符串）
        - ans（字符串）

        注意：
        - task_id 必须与输入完全一致
        - ques 必须与输入完全一致（不要改写）
        - Answer_type 必须与输入完全一致
        - items 顺序必须与输入一致
        - 不要输出任何额外文字
        - 不要使用 markdown 代码块
        - 输出必须以 "{" 开头，以 "}" 结尾

        ========================
        六、第一性原理推理链条规范（强制，核心）
        ========================
        你输出的 solu 必须体现“第一性原理链条 + 教学科普性”，不得过短、不得只代公式。

        1) 思维深度必须至少达到{edu_level}水平：
        - 禁止“一行代公式直接算完”的解法。
        - 必须体现推导、变形、建模、估算或可复现计算。

        2) 每道题的 solu 必须包含至少一种“第一性原理链条来源”：
        - 从基本方程推导（如薛定谔方程、波动方程、扩散/漂移-扩散方程、能量泛函、守恒律等）
        - 从定义推出结论（如态密度、能带、应力应变、缺陷形成能、化学势、费米能级等）
        - 从边界条件/对称性出发推导结果（如周期性边界、晶格对称、选择定则等）

        3) 不同 Answer_type 的推理长度与结构要求：
        - calculation：
        a) solu 至少包含 2 个推导/变形步骤后再代入数值
        b) 必须包含一次单位一致性或量纲检查（明确写出检查过程或结论）
        c) 若涉及近似（如忽略高阶项/小量），必须说明近似依据

        - multiple_choice：
        a) solu 必须逐项排除至少 3 个干扰项（说明为什么错）
        b) 不能只写“显然选X”，必须给出判据/推导逻辑

        - code：
        a) solu 必须给出 Python 代码用于计算/验证一个非平凡结果
        b) 代码必须体现“建模 + 计算”，不得只 print 常数或只输出输入参数。
        c) solu 里禁止出现 ```，code题的代码用普通文本缩进/前缀标记即可
        d) 必须解释代码在验证什么物理/材料结论（用一句话说明即可）

        - short_text：
        a) solu 仍需给出“从定义/方程/对称性”到结论的推理链条
        b) ans 只保留一句可判定结论

        4) 推理链条建议使用统一格式（强烈建议照此组织）：
        - Step 1：明确物理/材料模型与假设（必要时），也可以写出一些拓展性的背景知识用于科普教学，可以体现跨学科拓展性
        - Step 2：写出第一性原理起点（方程/定义/守恒律/能量泛函）
        - Step 3：推导或变形得到可计算表达式
        - Step 4：代入参数/边界条件得到结果
        - Step 5：单位/量纲检查与合理性检验（数量级/极限情况）
        - Step 6：给出最终答案（与 ans 一致）

        5) 每题必须避免歧义：
        - 所有符号必须定义
        - 数值必须给全（含单位）
        - 输出必须唯一，不允许“视情况而定”

        ========================
        七、输出 JSON 结构示例（严格遵循，字段名必须完全一致，不许添加或缩减字段）
        ========================
        {{
        "items": [
            {{
            "task_id": 1,
            "ques": "...",
            "Answer_type": "calculation",
            "solu": "...",
            "ans": "..."
            }}
        ]
        }}

        现在开始逐题求解并输出。
        """
    try:
        response = client.chat.completions.create(
            model = model_name,
            messages = [{"role":"system","content":"你是一个严格遵循 JSON 格式输出的科学专家。输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于后续处理。"},
                        {"role":"user","content":prompt}],
            temperature = 0.3,
        )
        raw_content = response.choices[0].message.content
        # 尝试用 json_repair 自动修复并解析
        try:
            # json_repair 极其强大，它会自动处理 Markdown、未转义的换行、缺少的括号
            data = json_repair.loads(raw_content)
        except Exception as e:
            print(f"json_repair 也救不回来，放弃此条: {e}")
            return []
        # 2.对AI未按要求返回的数据进行修复
        items = []
        if isinstance(data, dict):
            # 情况A: 标准结构 {"items": [...]}
            if "items" in data and isinstance(data["items"], list):
                items = data["items"]
            # 情况B: 单个对象 {...}，没有 items 包裹
            else:
                items = [data]
        elif isinstance(data, list):
            # 情况C: 直接是个列表 [...]
            items = data    
        prob_map = {p.task_id:p for p in prob_list}
        for item in items:
            try:
                tid = item.get("task_id")
                if tid not in prob_map: continue
                prob = Problems(
                    task_id = tid,
                    ques = prob_map[tid].ques,
                    Answer_type = prob_map[tid].Answer_type,
                    solu = item.get("solu",""),
                    ans = item.get("ans",""),
                    field = field
                )
                solv_list.append(prob)
            except KeyError as ke:
                print(f"解题字段缺失，跳过该题：{ke}")
    except Exception as e:
        print(f"为子领域【{field}】求解题目时出错：{e}")
        time.sleep(1)
    return solv_list

def validate_agent(client:OpenAI,model_name:str,prob_list:list,solv_list:list) -> list:
    valid_items = []
    solv_dict = {prob.task_id:prob for prob in solv_list}
    for prob in prob_list:
        solv_prob = solv_dict.get(prob.task_id)
        if not solv_prob: continue
        # 答案字符串完全一致
        if prob.ans.strip() == solv_prob.ans.strip():
            valid_items.append(solv_prob)
            continue
        judge_input_json = json.dumps({
            "task_id": prob.task_id,
            "Answer_type": prob.Answer_type,
            "ques": prob.ques,
            "gen_ans": prob.ans,
            "solv_ans": solv_prob.ans},
            ensure_ascii=False, 
            indent=4)
        prompt = f"""
            你是一个“答案等价性裁判”。你不需要重新解题，只需要判断 gen_ans 与 solv_ans 是否等价。
            注意：你不是解题者，不要尝试推导正确答案。
            输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于后续处理。

            你将收到一个 JSON，字段为：
            - task_id
            - Answer_type （只能是 multiple_choice / calculation / code / short_text）
            - ques
            - gen_ans
            - solv_ans

            你必须输出且只能输出一个 JSON 对象，包含以下字段（字段名必须完全一致）：
            - task_id (整数，原样返回)
            - equivalent (boolean)：等价为 true，不等价为 false

            ========================
            等价判定规则（必须严格执行）
            ========================
            1) Answer_type = "multiple_choice"
            - gen_ans 和 solv_ans 忽略首尾空格后，必须是单个大写字母 A/B/C/D
            - 两者字母相同 => 等价
            - 否则 => 不等价

            2) Answer_type = "calculation"
            - gen_ans 与 solv_ans 必须都满足格式："<数值> <单位>"
            - 单位字符串必须完全一致（区分大小写），否则不等价
            - 数值允许科学计数法
            - 若两者相对误差 <= 1e-3 视为等价
            - 任一无法解析出数值 => 不等价

            3) Answer_type = "code"
            - 样品阶段：语义等价即可
            - 语义/逻辑/结果匹配即可判定为等价

            4) Answer_type = "short_text"
            - 样品阶段：语义等价即可
            - 语义/逻辑/结果匹配即可判定为等价
            ========================
            输出约束（非常重要）
            ========================
            - 只输出 JSON，不要输出任何额外文字
            - 不要输出 markdown 代码块
            - 输出必须以 {{ 开头，以 }} 结尾

            输入如下（JSON）：
            {judge_input_json}
            """
        try:
            response = client.chat.completions.create(
                model = model_name,
                messages = [{"role":"system","content":"你是一个严格遵循 JSON 格式输出的科学专家。输出必须严格按照prompt中指定的json格式且禁止包含任何多余字符（极其重要），以便用于后续处理。"},
                            {"role":"user","content":prompt}],
                temperature = 0.1,
            )
            raw_content = response.choices[0].message.content
            try:
                data = json_repair.loads(raw_content)
            except Exception as e:
                print(f"json_repair 也救不回来，放弃此条: {e}")
                return []
            task_id = data.get("task_id")
            equivalent = data.get("equivalent", False)
            if equivalent and task_id == prob.task_id:
                valid_items.append(solv_prob)
        except Exception as e:
            print(f"裁判 task_id={prob.task_id} 时出错：{e}")
            time.sleep(1)
    return valid_items
