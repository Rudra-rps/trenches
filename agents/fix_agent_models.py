"""
Fix invalid model names in agent YAML files
Replaces non-existent models with valid ones
"""

import os
import yaml
from pathlib import Path

# Model mapping: invalid -> valid replacement
MODEL_FIXES = {
    # Invalid Groq models -> Valid Groq models
    'llama-3.1-70b-instant': 'llama-3.3-70b-versatile',
    'mixtral-8x7b-instant': 'llama-3.3-70b-versatile',
    'qwen-2.5-72b-instant': 'llama-3.3-70b-versatile',
    'llama3-groq-70b-8192-tool-use-preview': 'llama-3.3-70b-versatile',
    
    # GPT models -> Keep (will be routed to Anthropic via auto-detection)
    # 'gpt-4o-mini': 'claude-3-haiku-20240307',  # Already handled by llm_client.py
    
    # Claude models are already valid, no changes needed
}

def fix_agent_yaml(yaml_path):
    """Fix model name in a single YAML file"""
    try:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        # Check if model field exists (under 'llm' section)
        if 'llm' in data and 'model' in data['llm']:
            old_model = data['llm']['model']
            
            if old_model in MODEL_FIXES:
                new_model = MODEL_FIXES[old_model]
                data['llm']['model'] = new_model
                
                # Write back to file
                with open(yaml_path, 'w', encoding='utf-8') as f:
                    yaml.dump(data, f, default_flow_style=False, sort_keys=False)
                
                print(f"✅ Fixed {yaml_path.name}: {old_model} -> {new_model}")
                return True
            else:
                print(f"⏭️  Skipped {yaml_path.name}: {old_model} (valid or auto-routed)")
                return False
        else:
            print(f"⚠️  No LLM config in {yaml_path.name}")
            return False
            
    except Exception as e:
        print(f"❌ Error processing {yaml_path.name}: {e}")
        return False

def main():
    """Fix all agent YAML files"""
    agent_spec_dir = Path(__file__).parent / "agent_spec"
    
    if not agent_spec_dir.exists():
        print(f"❌ Agent spec directory not found: {agent_spec_dir}")
        return
    
    yaml_files = list(agent_spec_dir.glob("agent_*.yaml"))
    print(f"Found {len(yaml_files)} agent YAML files\n")
    
    fixed_count = 0
    for yaml_file in yaml_files:
        if fix_agent_yaml(yaml_file):
            fixed_count += 1
    
    print(f"\n✅ Fixed {fixed_count} agent files")
    print("🚀 Agents will now use valid models!")

if __name__ == "__main__":
    main()
