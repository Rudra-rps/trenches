"""
Demonstration of the upgraded prompt engine.

This script shows:
1. Loading a real agent configuration
2. Creating simulation context
3. Generating prompts with the new PromptAssembler
4. Showing the difference between old and new prompts
"""

import sys
from pathlib import Path
import yaml

# Add agents directory to path
sys.path.insert(0, str(Path(__file__).parent))

from core.prompt_assembler import (
    PromptAssembler,
    create_simulation_events_from_context
)
from models.entities import Tweet, SimulationContext


def load_agent_config(agent_file: Path) -> dict:
    """Load agent configuration from YAML file"""
    with open(agent_file, 'r') as f:
        return yaml.safe_load(f)


def create_demo_context() -> SimulationContext:
    """Create a demo simulation context"""
    context = SimulationContext()
    context.trending_tokens = ['BTC', 'ETH', 'SOL', 'DOGE']
    context.activity_level = 'high'
    context.sentiment = 'positive'
    context.time_context = 'evening'
    context.recent_tweets = [
        Tweet(agent_id='agent_trader_05', content='Just bought the dip. This is accumulation season!'),
        Tweet(agent_id='agent_analyst_12', content='On-chain metrics suggest we\'re entering a new phase'),
        Tweet(agent_id='agent_skeptic_20', content='Still not convinced. Seen this pattern too many times'),
        Tweet(agent_id='agent_whale_08', content='Moved 5000 ETH. Making strategic positioning'),
        Tweet(agent_id='agent_degen_15', content='Aping into this new Solana project. DYOR but looks solid'),
    ]
    return context


def create_demo_events() -> list:
    """Create demo simulation events"""
    return [
        "BTC dropped 3% but recovered quickly in the last hour",
        "Major whale moved 10,000 ETH to a cold wallet",
        "New DeFi protocol launched on Solana with $50M TVL",
        "Fed announcement scheduled for tomorrow",
        "On-chain activity shows accumulation by long-term holders"
    ]


def demonstrate_prompt_quality():
    """Demonstrate the new prompt quality"""
    
    print("\n" + "=" * 80)
    print("TRENCHES PROMPT ENGINE UPGRADE DEMONSTRATION")
    print("=" * 80 + "\n")
    
    # Load a real agent config
    agent_spec_dir = Path(__file__).parent / "agent_spec"
    
    # Try to find an interesting agent
    agent_files = list(agent_spec_dir.glob("agent_influencer_*.yaml"))
    if not agent_files:
        agent_files = list(agent_spec_dir.glob("agent_*.yaml"))
    
    if not agent_files:
        print("No agent configuration files found!")
        return
    
    # Use the first agent found
    agent_file = agent_files[0]
    print(f"📁 Loading agent: {agent_file.name}")
    agent_config = load_agent_config(agent_file)
    
    print(f"🤖 Agent: {agent_config.get('alias', 'Unknown')} (@{agent_config.get('id', 'unknown')})")
    print(f"   Classification: {agent_config.get('classification', 'Unknown')}")
    print(f"   Domain: {agent_config.get('domain', 'Unknown')}")
    print()
    
    # Create context
    context = create_demo_context()
    events = create_demo_events()
    
    print("📊 Simulation Context:")
    print(f"   Trending: {', '.join(context.trending_tokens)}")
    print(f"   Activity: {context.activity_level}")
    print(f"   Sentiment: {context.sentiment}")
    print(f"   Recent tweets: {len(context.recent_tweets)} agents active")
    print(f"   Events: {len(events)} major events")
    print()
    
    # Generate prompt with new assembler
    print("🔧 Generating enhanced prompt with PromptAssembler...")
    assembler = PromptAssembler()
    
    enhanced_prompt = assembler.build(
        agent_config=agent_config,
        simulation_events=events,
        recent_agent_posts=context.recent_tweets,
        context=context,
        action_type="tweet"
    )
    
    print("\n" + "=" * 80)
    print("GENERATED ENHANCED PROMPT")
    print("=" * 80)
    print(enhanced_prompt)
    print("=" * 80 + "\n")
    
    # Analyze the prompt
    print("📈 Prompt Analysis:")
    print(f"   Length: {len(enhanced_prompt)} characters")
    print(f"   Contains personality: {'✓' if 'PERSONALITY' in enhanced_prompt else '✗'}")
    print(f"   Contains biases: {'✓' if 'COGNITIVE PROFILE' in enhanced_prompt or 'Biases' in enhanced_prompt else '✗'}")
    print(f"   Contains origin story: {'✓' if 'ORIGIN' in enhanced_prompt else '✗'}")
    print(f"   Contains skills: {'✓' if 'SKILLS' in enhanced_prompt else '✗'}")
    print(f"   Contains simulation events: {'✓' if any(event[:30] in enhanced_prompt for event in events) else '✗'}")
    print(f"   Contains other agents: {'✓' if 'agent_trader' in enhanced_prompt or 'agent_analyst' in enhanced_prompt else '✗'}")
    print(f"   Contains style rules: {'✓' if 'STYLE REQUIREMENTS' in enhanced_prompt else '✗'}")
    print(f"   Forbids generic phrases: {'✓' if 'to the moon' in enhanced_prompt and '✗' in enhanced_prompt else '✗'}")
    print()
    
    # Show what the prompt enforces
    print("🎯 What this prompt enforces:")
    print("   ✓ Agent uses their unique personality traits")
    print("   ✓ Agent references simulation events")
    print("   ✓ Agent can interact with other agents")
    print("   ✓ No generic crypto spam (WAGMI, to the moon, etc.)")
    print("   ✓ Human-like, insightful, entertaining content")
    print("   ✓ Max 220 characters")
    print("   ✓ Personality-driven decision making")
    print()
    
    print("=" * 80)
    print("✅ DEMONSTRATION COMPLETE")
    print("=" * 80)
    print()
    print("🚀 The new prompt engine will generate:")
    print("   • Personality-driven tweets that reflect agent traits")
    print("   • Context-aware content referencing simulation events")
    print("   • Inter-agent interactions (roasting, agreeing, amplifying)")
    print("   • No more generic 'to the moon 🚀' spam")
    print("   • Human-like, witty, dramatic, or analytical content")
    print()
    print("💡 To use this in simulation:")
    print("   The prompt_engine.py now automatically uses PromptAssembler")
    print("   Just run your simulation as normal!")
    print()


if __name__ == "__main__":
    demonstrate_prompt_quality()
