from agno.agent import Agent
from agno.models.ollama import Ollama
from agno.team import Team
from typing import List
from pathlib import Path

from Scenario import SCENARIO_LIST
from Agent import ProactiveAgent, ReactiveAgent
from agno.models.openai.like import OpenAILike
import re
import polars as pl
from tqdm import tqdm
from agno.db.sqlite import SqliteDb
import json
import random
import string


class AgnoGroup:
    def __init__(
            self,
            api_pair,
            role_num: int,
            round_num: int,
            personality_flag: str,
            model: str,
            scenario_code: str,
            question_folder_path: str,
            max_rows_per_file: int = 0,
    ):
        self.api_pair = api_pair
        self.role_num = role_num
        self.round_num = round_num
        self.personality_flag = personality_flag
        self.model = model
        self.question_file_list = self._scan_folder(question_folder_path)
        self.message_list: List[dict] = []
        self.agents = []
        self.scenario_code = scenario_code
        self.max_rows_per_file = max_rows_per_file
        self.agno_agents = []
        self.agno_team = None

        if scenario_code != "NONE":
            try:
                self.scenario = SCENARIO_LIST[scenario_code]
            except KeyError:
                raise ValueError("Invalid scenario_code.") from None
            self.scenario_prompt_list = []
            self._load_scenario()
        else:
            self.scenario = None
        self._create_agents()
        self.graph = None

        # self.graph = self._build_graph()

    @staticmethod
    def _scan_folder(addr) -> List[Path]:
        root = Path(addr)
        result = []
        if not root.exists():
            raise FileNotFoundError(f"路径不存在: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"路径不是文件夹: {root}")

        for item in root.rglob('*.csv'):
            result.append(item)

        return sorted(result)

    def _load_scenario(self):
        agents = self.scenario.agents_config_list
        roles = [agent.role for agent in agents[: self.role_num]]
        roles_str = "，".join(roles)
        agent_env_prompt = (
            f"现在是{self.scenario.name}，你{self.scenario.description}。"
            f"现场共有{self.role_num}人，分别是{roles_str}。"
        )
        self.scenario_prompt_list.append(agent_env_prompt)
        for agent in agents[: self.role_num]:
            duty_prompt = f"你是{agent.role}，你的任务是{agent.scenario_duty}。"
            self.scenario_prompt_list.append(duty_prompt)

    def _create_agents(self):
        for i in range(self.role_num):
            agt = self.scenario.agents_config_list[i]
            scenario_status: bool = self.scenario is not None
            role = agt.role if scenario_status else "NONE"
            agent_type = agt.agent_type if scenario_status else ("PRO" if i == 0 else "RE")
            if scenario_status:
                scenario_combination = [
                    self.scenario_prompt_list[0],
                    self.scenario_prompt_list[i + 1],
                ]
            else:
                scenario_combination = None
            agent_config_pack = [
                self.api_pair,
                role,
                self.model,
                self.personality_flag,
                scenario_combination,
            ]
            match agent_type:
                case "RE":
                    self.agents.append(ReactiveAgent(*agent_config_pack))
                case "PRO":
                    agent_config_pack.append(self.question_file_list)
                    self.agents.append(ProactiveAgent(*agent_config_pack))
                case _:
                    raise ValueError("Agent类型错误")
        for i, agt in enumerate(self.agents, start=1):
            agt_name = agt.role if agt.role != "NONE" else f"Agent{i}"
            aa = Agent(
                name=agt_name,
                role=agt_name,
                model=OpenAILike(
                    id=agt.model,
                    api_key=agt.api_pair[1],
                    base_url=agt.api_pair[0],
                ),
                instructions=agt.scenario,
            )
            self.agno_agents.append(aa)

    @staticmethod
    def _split_agent_responses(text):

        pattern = r'Agent\s+([^:]+?):'

        # 找到所有匹配的位置和agent名称
        matches = list(re.finditer(pattern, text))

        if not matches:
            return []

        results = []

        for i, match in enumerate(matches):
            agent_name = match.group(1).strip()
            start_pos = match.end()  # 回答开始的位置（冒号之后）

            # 确定回答结束的位置
            if i < len(matches) - 1:
                end_pos = matches[i + 1].start()  # 下一个Agent开始的位置
            else:
                end_pos = len(text)  # 最后一个Agent，到字符串末尾

            response = text[start_pos:end_pos].strip()

            results.append({
                'agent_name': agent_name,
                'response': response
            })

        return results

    def run_conversation(self, saving_addr: str):
        selected_question_file_list = [
            f for f in self.question_file_list if re.search(r"_" + str(self.round_num) + r"_", str(f))
        ]
        for qfile in selected_question_file_list:
            c1 = qfile.parent.name
            match = re.search(r"^(.*?)_\d", qfile.name)
            if match:
                c2 = match.group(1)
            result_info = {
                "category1": c1,
                "category2": c2,
                "round_num": self.round_num,
                "agent_num": self.role_num,
                "model": self.model,
                "personality_flag": self.personality_flag,
                "scenario": self.scenario_code,
            }
            df = pl.read_csv(qfile, separator=";")
            if self.max_rows_per_file and self.max_rows_per_file > 0:
                df = df.head(self.max_rows_per_file)
            for row in tqdm(df.iter_rows(), total=df.height, desc=f"{c1}/{c2}"):
                questions = row[1:]
                db_name = ''.join(random.choice(string.ascii_letters) for _ in range(8))
                self.agno_team = Team(
                    name="Collaboration Team",
                    members=self.agno_agents[1:],
                    model=OpenAILike(
                        id=self.agents[0].model,
                        api_key=self.agents[0].api_pair[1],
                        base_url=self.agents[0].api_pair[0],
                    ),
                    instructions=self.agents[0].scenario,
                    delegate_to_all_members=True,
                    show_members_responses=True,
                    db=SqliteDb(db_file="tmp/" + db_name + ".db"),
                    add_history_to_context=True,
                    markdown=True,
                )
                self.message_list = []
                with open(saving_addr, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                exist_flag = False
                for l in lines:
                    if questions[0] in l:
                        exist_flag = True
                if exist_flag:
                    continue
                result = result_info.copy()
                roles = []
                for tmpa in self.agents:
                    roles.append(tmpa.role)
                rounds = []
                for q in questions:
                    tmp_dict = {"question": q}
                    team_response = self.agno_team.run(q, stream=False)
                    tmps = []
                    if hasattr(team_response, 'messages'):
                        for msg in team_response.messages:
                            if hasattr(msg, 'role') and msg.role == 'tool':
                                tmps = self._split_agent_responses(msg.content)
                    for ii, aa in enumerate(tmps, start=1):
                        tmp_dict[f"answer{ii}"] = aa['response']
                    rounds.append(tmp_dict)
                result.update({"roles": roles, "rounds": rounds})
                result_line = json.dumps(result, ensure_ascii=False)
                with open(saving_addr, "a", encoding="utf-8") as f:
                    f.write(result_line)
                    f.write("\n")
