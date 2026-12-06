# How LangChain and LangGraph Are Used in This Project

## Project context

This project uses an AI model to plan actions for a RoboDK kitting station.
The station contains supply bins, tray slots, and a return position. A user
can give an order such as:

> Replace the short spacer in slot 2 with a long spacer.

The system must turn that order into safe robot actions, check the actions,
execute them in RoboDK, and recover or ask an operator when something goes
wrong.

## What LangChain does

LangChain is used for the **AI planning part** of the project. It connects the
prompt, the language model, and the structured result.

The planner works like this:

1. The application loads the current cell state, the available functions, and
   the safety rules from `config/capability.yaml`.
2. `prompt_builder.py` creates a prompt containing the user order, the current
   cell state, and the available robot capabilities.
3. `chat_models.py` selects the configured model, such as Ollama or Groq.
4. `planner_chain.py` sends the prompt to the model.
5. LangChain's `with_structured_output` converts the model response into the
   Pydantic `PlannerOutput` schema.

The model must return exactly one of these results:

- A **plan** containing robot steps.
- A **question** when information is missing or ambiguous.
- A **refusal** when the requested operation is unsafe or unsupported.

For example, the model may produce a plan containing actions such as:

```text
move_to -> pick -> move_to -> place
```

LangChain does **not** directly operate the robot. The model only proposes a
plan. The ordinary Python code and the RoboDK cell execute the actions after
the plan has passed the checker.

The main LangChain implementation is in:

- `langchain_app/prompt_builder.py`
- `langchain_app/chat_models.py`
- `langchain_app/planner_chain.py`
- `langchain_app/schemas.py`

## What LangGraph does

LangGraph is used for the **control loop around the planner**. It represents
the process as a state graph with nodes and conditional routes.

The graph contains these main nodes:

1. **Plan** - ask the LangChain planner for a plan.
2. **Check** - validate the plan using the Python checker.
3. **Execute step** - run one approved function on the RoboDK cell.
4. **Ask operator** - request human help when the system cannot continue.
5. **Stop** - finish with a success or failure status.

The normal flow is:

```text
Plan -> Check -> Execute step -> Execute next step -> Stop
```

The graph stores information such as:

- The current order.
- The current RoboDK cell state.
- The generated plan.
- The current step number.
- Checker rejection reasons.
- Execution failures.
- The retry counter.
- Whether the system is using open-loop or closed-loop control.

## Error handling and recovery

LangGraph decides what happens after each result:

- If the plan is valid, execution starts.
- If the checker rejects the plan, the rejection reason is added to the
  planner history and a corrected plan is requested.
- If the model returns an invalid format, the planner is retried up to the
  configured retry limit.
- If a robot action fails in **closed-loop mode**, the system reads the new
  cell state and replans.
- If a robot action fails in **open-loop mode**, the system stops instead of
  replanning.
- If retries are exhausted, or the model asks a question or refuses, the
  system asks an operator.

This makes LangGraph the supervisor that controls when the AI may plan, when
the checker must approve a plan, when robot actions may run, and when the
system must stop safely.

The main LangGraph implementation is in:

- `orchestrator/graph.py`
- `orchestrator/state.py`
- `orchestrator/operator_console.py`

## Why both libraries are used

LangChain and LangGraph solve different problems:

| Library | Responsibility |
| --- | --- |
| LangChain | Build the prompt, call the language model, and parse the model's answer |
| LangGraph | Control the complete workflow, including checking, execution, retries, failures, and human intervention |

Using both keeps the design controlled. The language model is useful for
understanding natural-language orders and creating a sequence of actions, but
it is not trusted to execute actions by itself. The checker, RoboDK cell, and
execution rules remain normal Python components.

## Complete example

For an order to replace a part:

1. The user submits the order.
2. LangChain gives the order and current cell state to the model.
3. The model returns a structured plan.
4. LangGraph sends the plan to the checker.
5. If approved, LangGraph executes each step on the RoboDK cell.
6. The cell state is read again after every step.
7. If all steps succeed, the run ends with `SUCCESS`.
8. If a step fails, LangGraph either replans in closed-loop mode or stops in
   open-loop mode.
9. All important events are written to the project logs.

In one sentence: **LangChain is the AI planner, while LangGraph is the
supervisor that safely manages the planner and the robot workflow.**
