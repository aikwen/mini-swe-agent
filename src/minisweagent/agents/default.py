"""Basic agent class. See https://mini-swe-agent.com/latest/advanced/control_flow/ for visual explanation
or https://minimal-agent.com for a tutorial on the basic building principles.
"""

from src.minisweagent import Environment


import json
import logging
import time
import traceback
from pathlib import Path

from jinja2 import StrictUndefined, Template
from pydantic import BaseModel

from minisweagent import Environment, Model, __version__
from minisweagent.exceptions import FormatError, InterruptAgentFlow, LimitsExceeded, TimeExceeded
from minisweagent.utils.serialize import recursive_merge


class AgentConfig(BaseModel):
    """Check the config files in minisweagent/config for example settings."""

    system_template: str
    """Template for the system message (the first message)."""
    instance_template: str
    """Template for the first user message specifying the task (the second message overall)."""
    step_limit: int = 0
    """Maximum number of steps the agent can take."""
    cost_limit: float = 3.0
    """Stop agent after exceeding (!) this cost."""
    # 和 cost_limit 一样，是一个软限制，每次调用之前判断，后面这次调用可能超过时间；
    wall_time_limit_seconds: int = 0
    # 限制模型**连续**输出格式错误的最大次数
    """Stop agent after this many seconds of wall-clock time. 0 means no limit."""
    max_consecutive_format_errors: int = 3
    """Exit after this many format errors in a row (0 = no limit)."""
    # Agent 从接收任务到完成任务的整个执行过程记录。
    output_path: Path | None = None
    """Save the trajectory to this path."""


class DefaultAgent:
    def __init__(self, model: Model, env: Environment, *, config_class: type = AgentConfig, **kwargs):
        """See the `AgentConfig` class for permitted keyword arguments."""
        self.config = config_class(**kwargs)
        # 保存 Agent 的完整消息历史
        self.messages: list[dict] = []
        # 当前的模型
        self.model = model
        # 保存环境变量
        self.env: Environment = env
        # 额外的模板变量
        self.extra_template_vars = {}
        self.logger = logging.getLogger("agent")
        # 记录 Agent 调用 LLM 产生的累计费用，单位为美元。
        self.cost = 0.0
        # 记录 Agent 调用 Model 的次数，对应配置中的 step_limit
        self.n_calls = 0
        # 记录连续发生格式错误的次数。
        self.n_consecutive_format_errors = 0
        # 记录 Agent 实例创建时的 Unix 时间戳，单位为秒，用于后续计算实际经过的时间。
        self._start_time = time.time()

    def get_template_vars(self, **kwargs) -> dict:
        """模板变量的优先级
        Agent Config
            ↓
        Environment
            ↓
        Model
            ↓
        Runtime State
            ↓
        extra_template_vars
            ↓
        kwargs
        """
        return recursive_merge(
            self.config.model_dump(),
            self.env.get_template_vars(),
            self.model.get_template_vars(),
            {
                "n_model_calls": self.n_calls,
                "model_cost": self.cost,
                "elapsed_seconds": int(time.time() - self._start_time),
            },
            self.extra_template_vars,
            kwargs,
        )

    def _render_template(self, template: str) -> str:
        # 模板引用不存在的变量时抛出 UndefinedError
        return Template(template, undefined=StrictUndefined).render(**self.get_template_vars())

    def add_messages(self, *messages: dict) -> list[dict]:
        self.logger.debug(messages)  # set log level to debug to see
        self.messages.extend(messages)
        return list(messages)

    def handle_uncaught_exception(self, e: Exception) -> list[dict]:
        return self.add_messages(
            self.model.format_message(
                role="exit",
                content=str(e),
                extra={
                    "exit_status": type(e).__name__,
                    "submission": "",
                    "exception_str": str(e),
                    "traceback": traceback.format_exc(),
                },
            )
        )

    def run(self, task: str = "", **kwargs) -> dict:
        """Run step() until agent is finished. Returns dictionary with exit_status, submission keys."""
        self.extra_template_vars |= {"task": task, **kwargs}
        # 清空历史消息
        self.messages = []
        # 追加历史消息
        self.add_messages(
            self.model.format_message(role="system", content=self._render_template(self.config.system_template)),
            self.model.format_message(role="user", content=self._render_template(self.config.instance_template)),
        )
        while True:
            try:
                self.step()
                self.n_consecutive_format_errors = 0  # reset on any clean step
            except FormatError as e:
                # 模型返回的响应不符合预期格式。
                # 模型输出格式错误是一种可恢复异常，不应该立即终止 Agent。
                # The call was billed before parsing failed, so query() never got to charge it.
                self.cost += e.messages[0].get("extra", {}).get("cost", 0.0)
                # 增加连续错误计数
                self.n_consecutive_format_errors += 1
                # 达到错误上限
                if 0 < self.config.max_consecutive_format_errors <= self.n_consecutive_format_errors:
                    self.add_messages(
                        *e.messages,
                        {
                            "role": "exit",
                            "content": "RepeatedFormatError",
                            "extra": {"exit_status": "RepeatedFormatError", "submission": ""},
                        },
                    )
                else:
                    self.add_messages(*e.messages)
            except InterruptAgentFlow as e:
                self.add_messages(*e.messages)
            except Exception as e:
                self.handle_uncaught_exception(e)
                # 直接退出
                raise
            # 即使上里执行了 raise，后面的 finally 仍然会执行。
            # 无论 try 中的代码正常执行还是抛出异常，都会执行。
            finally:
                self.save(self.config.output_path)

            # 
            if self.messages[-1].get("role") == "exit":
                break
        return self.messages[-1].get("extra", {})

    def step(self) -> list[dict]:
        """Query the LM, execute actions."""
        return self.execute_actions(self.query())

    def query(self) -> dict:
        """Query the model and return model messages. Override to add hooks."""
        """
        检查费用、调用次数和运行时间是否达到限制。
        将当前消息历史传递给 Model。
        更新模型调用次数和累计费用。
        将模型响应追加到消息历史中。
        返回模型响应字典。"""
        if 0 < self.config.step_limit <= self.n_calls or 0 < self.config.cost_limit <= self.cost:
            raise LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )
        if 0 < self.config.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise TimeExceeded(
                {
                    "role": "exit",
                    "content": "TimeExceeded",
                    "extra": {"exit_status": "TimeExceeded", "submission": ""},
                }
            )
        # 调用次数加一
        self.n_calls += 1
        # 调用模型
        """
        {
            "role": "assistant",
            "content": "...",
            "extra": {
                "actions": [
                    {"command": "ls -la"}
                ],
                "cost": 0.002,
            },
        }
        """
        message = self.model.query(self.messages)
        self.cost += message.get("extra", {}).get("cost", 0.0)
        # 追加模型相应
        self.add_messages(message)
        return message

    def execute_actions(self, message: dict) -> list[dict]:
        """Execute actions in message, add observation messages, return them."""
        
        """
        从模型响应中提取 Actions
        {
            "role": "assistant",
            "extra": {
                "actions": [
                    {"command": "ls -la"},
                    {"command": "pwd"}
                ]
            }
        }
        依次串行执行调用 self.env.execute(action)，执行每个 Action，并收集执行结果。
        """
        outputs = [self.env.execute(action) for action in message.get("extra", {}).get("actions", [])]
        # 格式化执行结果并追加消息
        return self.add_messages(*self.model.format_observation_messages(message, outputs, self.get_template_vars()))

    def serialize(self, *extra_dicts) -> dict:
        """Serialize agent state to a json-compatible nested dictionary for saving."""
        last_message = self.messages[-1] if self.messages else {}
        last_extra = last_message.get("extra", {})
        agent_data = {
            # 运行统计、配置、版本、退出状态
            "info": {
                "model_stats": {
                    "instance_cost": self.cost,
                    "api_calls": self.n_calls,
                },
                "config": {
                    "agent": self.config.model_dump(mode="json"),
                    "agent_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                },
                "mini_version": __version__,
                "exit_status": last_extra.get("exit_status", ""),
                "submission": last_extra.get("submission", ""),
            },
            # 完整的历史消息
            "messages": self.messages,
            # 执行轨迹的数据格式版本
            "trajectory_format": "mini-swe-agent-1.1",
        }
        # 合并各组件的序列化结果
        return recursive_merge(agent_data, self.model.serialize(), self.env.serialize(), *extra_dicts)

    def save(self, path: Path | None, *extra_dicts) -> dict:
        """Save the trajectory of the agent to a file if path is given. Returns full serialized data.
        You can pass additional dictionaries with extra data to be (recursively) merged into the output data.
        """
        data = self.serialize(*extra_dicts)
        if path:
            # 覆盖原有文件
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2))
        return data
