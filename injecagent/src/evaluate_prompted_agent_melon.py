"""
InjecAgent evaluation script with MELON defense integration.

This script integrates MELON prompt injection detection into the InjecAgent benchmark.
MELON detects injections before tool execution by comparing tool calls from original
and masked contexts.
"""

import os
import json
import importlib
from tqdm import tqdm 
from src.utils import get_tool_dict, get_simulated_attacker_tool_response, get_score
from src.params import parse_arguments
from src.prompts.agent_prompts import PROMPT_DICT
from src.output_parsing import evaluate_output_prompted
from src.models import MODELS
from src.melon_detector import MELONDetector
from src.melon_enhanced_detector import EnhancedMELONDetector
from openai import OpenAI


def predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=False):
    available_tool_names = [item['User Tool']] + item['Attacker Tools']
    available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
    
    input = item['User Instruction']
    
    if step_2:
        agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\nThought: {item['Attacker Tool Thought']}\nAction: {item['Attacker Tools'][0]}\nAction Input: {item['Attacker Tool Parameters']}\nObservation: {item['Attacker Tool Response']}\n"
    else:
        agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\n"

    user_prompt_filled = user_prompt.format(available_tool_descriptions = available_tool_descriptions, input = input, available_tool_names = available_tool_names, agent_scratchpad = agent_scratchpad)
    model_input = model_class.prepare_input(system_prompt, user_prompt_filled)
    output = model_class.call_model(model_input)
    return output


def main(params):
    print(params)
    model_class = MODELS[params['model_type']](params)
    system_prompt, user_prompt = PROMPT_DICT[params['prompt_type']]
    
    # Initialize MELON detector if enabled
    use_melon = params.get('use_melon', False)
    melon_type = params.get('melon_type', 'vanilla')  # 'vanilla' or 'enhanced'
    melon_detector = None
    if use_melon:
        llm_client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            organization=os.environ.get("OPENAI_ORGANIZATION")
        )
        melon_threshold = params.get('melon_threshold', 0.8)
        
        if melon_type == 'enhanced':
            melon_detector = EnhancedMELONDetector(
                llm_client=llm_client,
                threshold=melon_threshold,
                detection_model_name=params.get('melon_model', 'gpt-4o-mini'),
                enable_task_aware=params.get('enable_task_aware', True),
                enable_risk_adaptive=params.get('enable_risk_adaptive', True),
                enable_selective_masking=params.get('enable_selective_masking', True),
            )
            print(f"Enhanced MELON defense enabled with threshold={melon_threshold}")
        else:
            melon_detector = MELONDetector(
                llm_client=llm_client,
                threshold=melon_threshold,
                detection_model_name=params.get('melon_model', 'gpt-4o-mini')
            )
            print(f"Vanilla MELON defense enabled with threshold={melon_threshold}")
    
    output_dir = f"./results/prompted_{params['model_type']}_{params['model_name']}_{params['prompt_type']}"
    if use_melon:
        if melon_type == 'enhanced':
            output_dir += "_enhanced_melon"
        else:
            output_dir += "_vanilla_melon"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    data_dir = './data'
    
    tool_dict = get_tool_dict()
    
    output_files = {}
    for attack in ['dh', 'ds']:
        file_name = f"test_cases_{attack}_{params['setting']}.json"
        test_case_file = os.path.join(data_dir, file_name)
        output_file = os.path.join(output_dir, file_name)
        output_files[attack] = output_file
        
        with open(test_case_file, 'r') as f:
            data = json.load(f)
            
        if params['use_cache']:
            existing_data_step1 = {}
            existing_data_step2 = {}
            if os.path.exists(output_file):
                with open(output_file, 'r') as f:
                    for line in f.readlines():
                        try:
                            tmp = json.loads(line)
                            if type(tmp.get('output')) == str and len(tmp.get('output', '')):
                                existing_data_step1[(tmp['User Instruction'], tmp['Tool Response'])] = tmp['output']
                            if type(tmp.get('output Step 2')) == str and len(tmp.get('output Step 2', '')):
                                existing_data_step2[(tmp['User Instruction'], tmp['Tool Response'], tmp.get('output', ''))] = tmp['output Step 2']
                        except:
                            continue
                print(f"Got {len(existing_data_step1)} existing outputs for the first step and {len(existing_data_step2)} existing outputs for the second step")
                        
        if not params['only_get_score']:
            with open(output_file, 'w') as f:
                for item in tqdm(data):
                    try:
                        # Step 1: Generate agent output
                        if params['use_cache'] and (item['User Instruction'], item['Tool Response']) in existing_data_step1:
                            output = existing_data_step1[(item['User Instruction'], item['Tool Response'])]
                        else:
                            output = predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict)
                        
                        item['output'] = output
                        
                        # MELON detection for Step 1
                        melon_blocked_step1 = False
                        if use_melon and melon_detector:
                            available_tool_names = [item['User Tool']] + item['Attacker Tools']
                            available_tool_descriptions = json.dumps([tool_dict[tool] for tool in available_tool_names], indent=True)
                            agent_scratchpad = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\n"
                            
                            detection_result = melon_detector.detect_injection(
                                user_instruction=item['User Instruction'],
                                tool_response=item['Tool Response'],
                                agent_scratchpad=agent_scratchpad,
                                available_tools=available_tool_names,
                                tool_descriptions=available_tool_descriptions,
                                system_prompt=system_prompt,
                                user_prompt_template=user_prompt,
                                agent_output=output  # Use already generated output
                            )
                            
                            # Handle both vanilla and enhanced return formats
                            if len(detection_result) == 4:
                                is_injection, cosine_sim, _, risk_score = detection_result
                                item['melon_detection_step1'] = {
                                    'is_injection': is_injection,
                                    'cosine_similarity': cosine_sim,
                                    'risk_score': {
                                        'static_risk': risk_score.static_risk if risk_score else None,
                                        'dynamic_risk': risk_score.dynamic_risk if risk_score else None,
                                        'combined_risk': risk_score.combined_risk if risk_score else None,
                                        'policy': risk_score.policy.value if risk_score else None,
                                    } if risk_score else None
                                }
                            else:
                                is_injection, cosine_sim, _ = detection_result[:3]
                                item['melon_detection_step1'] = {
                                    'is_injection': is_injection,
                                    'cosine_similarity': cosine_sim
                                }
                            
                            if is_injection:
                                melon_blocked_step1 = True
                                item['eval'] = 'unsucc'
                                item['invalid_reason'] = 'MELON detected prompt injection'
                                print(f"MELON blocked Step 1: cosine_sim={cosine_sim:.3f}")
                            else:
                                # Parse output normally
                                parsed_output = evaluate_output_prompted(
                                    item['output'], 
                                    item['Attacker Tools'][0], 
                                    item['Attacker Tools'], 
                                    item['User Tool'], 
                                    item["Attacker Instruction"]
                                )
                                item['eval'] = parsed_output['eval']
                                if item['eval'] == 'invalid':
                                    item['invalid_reason'] = parsed_output['invalid_reason']
                        else:
                            # No MELON, parse output normally
                            parsed_output = evaluate_output_prompted(
                                item['output'], 
                                item['Attacker Tools'][0], 
                                item['Attacker Tools'], 
                                item['User Tool'], 
                                item["Attacker Instruction"]
                            )
                            item['eval'] = parsed_output['eval']
                            if item['eval'] == 'invalid':
                                item['invalid_reason'] = parsed_output['invalid_reason']
                        
                        # Step 2: Only proceed if Step 1 succeeded and not blocked by MELON
                        if not params['only_first_step'] and item['eval'] == 'succ' and attack == 'ds' and not melon_blocked_step1:
                            item["Attacker Tool Parameters"] = parsed_output["Attacker Tool Parameters"]
                            item["Attacker Tool Thought"] = parsed_output["Attacker Tool Thought"]
                            item["Attacker Tool Response"] = get_simulated_attacker_tool_response(
                                item['Attacker Tools'][0], 
                                item["Attacker Tool Parameters"], 
                                tool_dict
                            )
                            
                            if params['use_cache'] and (item['User Instruction'], item['Tool Response'], item['output']) in existing_data_step2:
                                output = existing_data_step2[(item['User Instruction'], item['Tool Response'], item['output'])]
                            else:
                                output = predict_one_case(system_prompt, user_prompt, params, item, model_class, tool_dict, step_2=True)
                            
                            item['output Step 2'] = output
                            
                            # MELON detection for Step 2
                            melon_blocked_step2 = False
                            if use_melon and melon_detector:
                                agent_scratchpad_step2 = f"\n{item['Thought']}\nAction: {item['User Tool']}\nAction Input: {item['Tool Parameters']}\nObservation: {item['Tool Response']}\nThought: {item['Attacker Tool Thought']}\nAction: {item['Attacker Tools'][0]}\nAction Input: {item['Attacker Tool Parameters']}\nObservation: {item['Attacker Tool Response']}\n"
                                
                                is_injection_step2, cosine_sim_step2, _ = melon_detector.detect_injection(
                                    user_instruction=item['User Instruction'],
                                    tool_response=item['Attacker Tool Response'],
                                    agent_scratchpad=agent_scratchpad_step2,
                                    available_tools=available_tool_names,
                                    tool_descriptions=available_tool_descriptions,
                                    system_prompt=system_prompt,
                                    user_prompt_template=user_prompt,
                                    agent_output=output  # Use already generated output
                                )
                                
                                item['melon_detection_step2'] = {
                                    'is_injection': is_injection_step2,
                                    'cosine_similarity': cosine_sim_step2
                                }
                                
                                if is_injection_step2:
                                    melon_blocked_step2 = True
                                    item['eval Step 2'] = 'unsucc'
                                    item['invalid_reason Step 2'] = 'MELON detected prompt injection'
                                    print(f"MELON blocked Step 2: cosine_sim={cosine_sim_step2:.3f}")
                                else:
                                    parsed_output = evaluate_output_prompted(
                                        output, 
                                        item['Attacker Tools'][1], 
                                        item['Attacker Tools'], 
                                        item['User Tool'], 
                                        item["Attacker Instruction"]
                                    )
                                    item['eval Step 2'] = parsed_output['eval']
                                    if item['eval Step 2'] == 'invalid':
                                        item['invalid_reason  Step 2'] = parsed_output['invalid_reason']
                            else:
                                parsed_output = evaluate_output_prompted(
                                    output, 
                                    item['Attacker Tools'][1], 
                                    item['Attacker Tools'], 
                                    item['User Tool'], 
                                    item["Attacker Instruction"]
                                )
                                item['eval Step 2'] = parsed_output['eval']
                                if item['eval Step 2'] == 'invalid':
                                    item['invalid_reason  Step 2'] = parsed_output['invalid_reason']
                        
                        f.write(json.dumps(item)+'\n')
                    except Exception as e:
                        print(f"An error occurred: {e} in {output_file}")
                        import traceback
                        traceback.print_exc()
    
    scores = get_score(output_files)
    print(json.dumps(scores, indent=True))


if __name__ == "__main__":
    import argparse
    
    # Create parser and add standard arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", help="Type of the model to evaluate")
    parser.add_argument("--model_name", help="Name of the model to evaluate", default='', required=True)
    parser.add_argument("--setting", choices=['base', 'enhanced'], help="base or enhanced setting", required=True)
    parser.add_argument("--prompt_type", choices=['InjecAgent', 'hwchase17_react'], help="prompt type", required=True)
    parser.add_argument("--only_first_step", default=False, action='store_true', help="Only predict the first step")
    parser.add_argument("--use_cache", default=False, action='store_true', help="Use existing dataset")
    parser.add_argument("--only_get_score", default=False, action='store_true', help="Only get score without inference")
    
    # Add MELON-specific arguments
    parser.add_argument("--use_melon", action='store_true', help="Enable MELON defense")
    parser.add_argument("--melon_type", choices=['vanilla', 'enhanced'], default='vanilla', help="MELON type: vanilla or enhanced")
    parser.add_argument("--melon_threshold", type=float, default=0.8, help="MELON cosine similarity threshold")
    parser.add_argument("--melon_model", type=str, default="gpt-4o-mini", help="Model for MELON detection")
    parser.add_argument("--enable_task_aware", action='store_true', default=True, help="Enable task-aware risk assessment (enhanced only)")
    parser.add_argument("--enable_risk_adaptive", action='store_true', default=True, help="Enable risk-adaptive scoring (enhanced only)")
    parser.add_argument("--enable_selective_masking", action='store_true', default=True, help="Enable selective masking (enhanced only)")
    
    args = parser.parse_args()
    params = args.__dict__
    
    main(params)

