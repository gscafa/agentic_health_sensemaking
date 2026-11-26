import time
from pathlib import Path
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelRetry
from pydantic import BaseModel, Field
from agentic_health_sensemaking.agents_configuration import load_agents, execute_retrieval, SensemakingDeps, PlanOutput, MAX_ITERATIONS, DATA_DICTIONARY
import docker
from agentic_health_sensemaking.base_helper_functions import (
    get_daily_summary,
    get_hourly_slice,
    get_ema_surveys,
    get_historical_weather,
)
from agentic_health_sensemaking.base_helper_functions import BASE_TOOLS

planner_agent, coding_agent, sensemaking_agent, presentation_agent = load_agents()

uid = "8391d8b451084771d0affcc26e34d773"
prompt = f"user {uid} was very happy during first half of june 2018 what could be the reason?"
shared_memory = SensemakingDeps(user_query=prompt, data_dictionary=DATA_DICTIONARY)




# Planner Agent
start_time = time.perf_counter()


while shared_memory.iteration < MAX_ITERATIONS and not shared_memory.is_complete:

    print(f"ITERATION N. {shared_memory.iteration}")
    print("PLANNER AGENT")
    result = planner_agent.run_sync(prompt, deps=shared_memory)

    plan_output: PlanOutput = result.output

    shared_memory.uid = uid
    shared_memory.query_type = plan_output.query_type
    shared_memory.triangulation_instructions = plan_output.triangulation_instructions


    retrieval_records = execute_retrieval(shared_memory.collected_data, plan_output.retrieval_functions)
    shared_memory.collected_data.extend(retrieval_records)

    


    print("\n\n")

    if(shared_memory.triangulation_instructions and shared_memory.collected_data and shared_memory.query_type in ["aggregate","diagnostic"]):

    # Coding Agent

        print("CODING AGENT")
        shared_memory.computed_data.clear()
        result = coding_agent.run_sync("Proceed", deps=shared_memory)


        
        #print(shared_memory)
        print("\n\n")
        

    # Sensemaking Agent
    print("SENSEMAKING AGENT")

    result = sensemaking_agent.run_sync("Answer the user query", deps=shared_memory)


    shared_memory.understanding = result.output.sensemaking
    shared_memory.is_complete = result.output.is_complete

    print(shared_memory)
    print(f"\n\nResponse: {shared_memory.understanding}")
    shared_memory.iteration += 1

elapsed_time = time.perf_counter() - start_time
print(f"\nElapsed time: {elapsed_time:.2f} seconds")

