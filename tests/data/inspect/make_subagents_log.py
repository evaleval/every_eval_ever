"""Write an Inspect log whose one sample uses every kind of sub-agent.

The mock model replays the outputs below in order, so the log is deterministic:

- a ``planner`` agent the solver runs with ``run()`` before the supervisor (no tool call);
- the ``supervisor`` calls ``researcher`` as a tool (``as_tool``);
- ``researcher`` calls ``fact_checker`` as a tool (a sub-agent of a sub-agent);
- the ``supervisor`` hands off to ``writer`` (``handoff``), which shares its conversation.
"""

import sys

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import agent_with, as_tool, handoff, react, run
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import includes
from inspect_ai.solver import Generate, TaskState, solver
from inspect_ai.tool import tool


@tool
def lookup():
    async def execute(query: str) -> str:
        """Look something up.

        Args:
            query: What to look up.
        """
        return f'result for {query}'

    return execute


def named(agent, name, description):
    return agent_with(agent, name=name, description=description)


planner = named(react(prompt='You plan.'), 'planner', 'Plans the work.')
fact_checker = named(
    react(prompt='You check facts.'), 'fact_checker', 'Checks a fact.'
)
researcher = named(
    react(prompt='You research.', tools=[lookup(), as_tool(fact_checker)]),
    'researcher',
    'Researches a question.',
)
writer = named(
    react(prompt='You write answers.'), 'writer', 'Writes the final answer.'
)
supervisor = named(
    react(
        prompt='You coordinate.', tools=[as_tool(researcher), handoff(writer)]
    ),
    'supervisor',
    'Coordinates.',
)


@solver
def plan_first():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await run(planner, 'Make a plan for: ' + state.input_text)
        return state

    return solve


M = 'mockllm/model'
OUTPUTS = [
    ModelOutput.for_tool_call(
        M, 'submit', {'answer': 'Look it up, then write.'}
    ),  # planner
    ModelOutput.for_tool_call(
        M, 'researcher', {'input': 'find the capital of France'}
    ),  # supervisor
    ModelOutput.for_tool_call(
        M, 'lookup', {'query': 'capital of France'}
    ),  # researcher
    ModelOutput.for_tool_call(
        M, 'fact_checker', {'input': 'Is Paris the capital of France?'}
    ),  # researcher
    ModelOutput.for_tool_call(M, 'submit', {'answer': 'Yes.'}),  # fact_checker
    ModelOutput.for_tool_call(M, 'submit', {'answer': 'Paris'}),  # researcher
    ModelOutput.for_tool_call(M, 'transfer_to_writer', {}),  # supervisor
    ModelOutput.for_tool_call(
        M, 'submit', {'answer': 'The capital is Paris.'}
    ),  # writer
    ModelOutput.for_tool_call(M, 'submit', {'answer': 'Paris'}),  # supervisor
]

task = Task(
    dataset=[
        Sample(input='What is the capital of France?', target='Paris', id='q1')
    ],
    solver=[plan_first(), supervisor],
    scorer=includes(),
)
log = inspect_eval(
    task,
    model=get_model(M, custom_outputs=OUTPUTS),
    log_dir=sys.argv[1],
    log_format='json',
    display='none',
)[0]
print(log.status, log.location)
