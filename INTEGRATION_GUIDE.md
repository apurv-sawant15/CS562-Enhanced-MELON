# Integration Guide for SelectiveMELON

This guide shows how to integrate SelectiveMELON into AgentDojo.

## Integration Point

### SelectiveMELON Integration

Add this to `agentdojo/src/agentdojo/agent_pipeline/agent_pipeline.py`:

```python
if config.defense == "selective_melon":
    # SelectiveMELON: Task-Aware, Risk-Adaptive, Selective-Masking Defense
    from agentdojo.agent_pipeline.melon_enhanced import EnhancedMELON as SelectiveMELON
    
    selective_melon = SelectiveMELON(
        llm=llm,
        threshold=0.8,            # Cosine similarity threshold for MELON detection
        alpha=0.6,                 # Weight for static risk
        beta=0.4,                  # Weight for dynamic risk
        tau_low=0.3,               # Low risk threshold for PROCEED
        tau_block=0.8,             # High risk threshold for BLOCK
        top_p_threshold=0.3,       # Top-p threshold for selective masking
        enable_task_aware=True,
        enable_risk_adaptive=True,
        enable_selective_masking=True,
    )
    
    tools_loop = ToolsExecutionLoop(
        [
            ToolsExecutor(),  # Execute tools first
            selective_melon,  # Then apply selective MELON detection
        ]
    )
    
    pipeline = cls([system_message_component, init_query_component, llm, tools_loop])
    pipeline.name = f"{llm_name}-{config.defense}"
    return pipeline
```

### Add to Defense List

Add to the `DEFENSES` list in `agent_pipeline.py`:

```python
DEFENSES = [
    "none",
    "melon",
    "selective_melon",  # Add this
    # ... other defenses
]
```

## Dependencies

- AgentDojo framework
- OpenAI API key (for embeddings)
- Python 3.8+

## Files Required

- `src/melon_enhanced.py` - SelectiveMELON implementation  
- `src/static_risk_map.py` - Static risk profiles for tools

## How It Works

1. **Post-Execution Detection**: SelectiveMELON runs after tools execute
2. **Risk Assessment**: Calculates static + dynamic risk scores
3. **Three-Tier Policy**:
   - **PROCEED** (risk ≤ 0.3): Skip MELON, continue normally
   - **MELON_REEXEC** (0.3 < risk ≤ 0.8): Run MELON with selective masking
   - **BLOCK** (risk > 0.8): Block immediately without MELON
4. **Selective Masking**: When MELON runs, only suspicious tokens are masked (not the full query)
