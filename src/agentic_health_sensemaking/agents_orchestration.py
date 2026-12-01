import time
from agentic_health_sensemaking.agents_configuration import (
    COLLEGE_EXPERIENCE_DATA_DICTIONARY,
    MAX_ITERATIONS,
    PlanOutput,
    SensemakingDeps,
    execute_retrieval,
    load_agents,
    ChatTurn
)

planner_agent, coding_agent, sensemaking_agent, presentation_agent = load_agents()
print("> ", end="")
uid = "8391d8b451084771d0affcc26e34d773"
prompt = f"How many steps did user {uid} take during summer 2020?"
print(prompt)
shared_memory = SensemakingDeps(data_dictionary=COLLEGE_EXPERIENCE_DATA_DICTIONARY)

while not prompt == "exit":

    shared_memory.user_query = prompt
    shared_memory.computed_data = []
    shared_memory.iteration = 0
    shared_memory.understanding = ""
    shared_memory.is_complete = False

    # Planner Agent
    start_time = time.perf_counter()
    planner_elapsed = 0.0
    coding_elapsed = 0.0
    sensemaking_elapsed = 0.0


    while shared_memory.iteration < MAX_ITERATIONS and not shared_memory.is_complete:

        print(f"ITERATION N. {shared_memory.iteration}")
        print("PLANNER AGENT")
        t0 = time.perf_counter()
        result = planner_agent.run_sync(prompt, deps=shared_memory)
        planner_elapsed += time.perf_counter() - t0

        plan_output: PlanOutput = result.output

        shared_memory.uid = plan_output.uid or uid
        shared_memory.query_type = plan_output.query_type
        shared_memory.triangulation_instructions = plan_output.triangulation_instructions


        retrieval_records = execute_retrieval(shared_memory.collected_data, plan_output.retrieval_functions)
        shared_memory.collected_data.extend(retrieval_records)

        


        print("\n\n")

        if(shared_memory.triangulation_instructions and shared_memory.collected_data and shared_memory.query_type in ["aggregate","diagnostic"]):

        # Coding Agent

            print("CODING AGENT")
            shared_memory.computed_data.clear()
            t0 = time.perf_counter()
            result = coding_agent.run_sync("Proceed", deps=shared_memory)
            coding_elapsed += time.perf_counter() - t0


            
            #print(shared_memory)
            print("\n\n")
            

        # Sensemaking Agent
        print("SENSEMAKING AGENT")

        t0 = time.perf_counter()
        result = sensemaking_agent.run_sync("Answer the user query", deps=shared_memory)
        sensemaking_elapsed += time.perf_counter() - t0


        shared_memory.understanding = result.output.sensemaking
        shared_memory.is_complete = result.output.is_complete

        print(shared_memory)
        print(f"\n\nResponse: {shared_memory.understanding}")
        shared_memory.iteration += 1

    elapsed_time = time.perf_counter() - start_time
    print("\n" + "=" * 40)
    print("EXECUTION TIME METRICS")
    print("=" * 40)
    print(f"Planner Agent:     {planner_elapsed:6.2f} s")
    print(f"Coding Agent:      {coding_elapsed:6.2f} s")
    print(f"Sensemaking Agent: {sensemaking_elapsed:6.2f} s")
    print("-" * 40)
    print(f"Total Elapsed:     {elapsed_time:6.2f} s")
    print("=" * 40)

    current_chat_turn: ChatTurn = {
        "user": prompt,
        "assistant": shared_memory.understanding
    }
    
    shared_memory.message_history.append(current_chat_turn)
    print("\n> ", end="")
    prompt = input()
    


