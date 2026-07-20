# MLAMC - Machine Learning Arbitrary Model Creator

Uses various existing tools and ties them up using a custom DSL. This allows AI to create a single DSL that will enable an end to end machine learning model creation pipeline to occur. To run, look through the example yaml.s in examples/ and ask AI to make a .yaml for whatever you want to make based off the information in docs/ .


I recommend running the langflow server to orchestrate this repo. it is incredibly easy and provides extensive debugging/trace information. to run it locally, use the following command:

```
OLLAMA_MODEL=gemma4:26b ./integrations/langflow/run_langflow.sh
```
[info] components : /workspace/integrations/langflow/components


To drive this with a local LLM instead of a coding-agent chat session, run
`llm_harness.py` against your Ollama install (`ollama serve` running locally):

```
uv run llm_harness.py "map a grocery store item to its expected price in the UK" --model qwen2.5:14b
```

It walks the same stages as `docs/CURSOR.md` (goal -> dataset\_discovery.py
index/search/inspect -> feature choice -> workflow.yaml -> dsl\_runner.py
--dry-run, with a bounded LLM repair loop on failure), stopping to confirm
with you at each step unless you pass `-y/--yes`. See the module docstring in
`llm_harness.py` for all flags.

I use ROCm so the dependencies may be a little strange here and there, I suggest you investigate and use dependencies that work best for your architecture. This project is run using uv.
