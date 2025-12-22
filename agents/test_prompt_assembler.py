"""
Tests for the advanced PromptAssembler and prompt generation system.

Run with: python -m pytest test_prompt_assembler.py -v
Or: python test_prompt_assembler.py
"""

import sys
from pathlib import Path

# Add agents directory to path
sys.path.insert(0, str(Path(__file__).parent))

from core.prompt_assembler import (
    PromptAssembler,
    PhraseFilter,
    create_simulation_events_from_context
)
from models.entities import Tweet, SimulationContext


def test_phrase_filter_detects_banned_phrases():
    """Test that phrase filter detects generic crypto spam"""
    
    test_cases = [
        ("Bitcoin is going to the moon! 🚀", True),
        ("WAGMI everyone!", True),
        ("This is the way", True),
        ("Time to load up on ETH", True),
        ("Diamond hands 💎🙌", True),
        ("Analyzing the market trends for BTC", False),
        ("Technical analysis suggests a reversal", False),
        ("Interesting developments in DeFi", False),
    ]
    
    for text, should_be_banned in test_cases:
        is_banned = PhraseFilter.contains_banned_phrase(text)
        assert is_banned == should_be_banned, f"Failed for: {text}"
    
    print("✓ Phrase filter working correctly")


def test_prompt_assembler_includes_personality():
    """Test that generated prompts include personality traits"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_01',
        'alias': 'Test Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {
            'description': 'A sarcastic analyst',
            'tone': 'sarcastic',
            'temperament': 'analytical',
            'emotionality': 'low',
            'decision_bias': 'data_driven'
        },
        'catchphrase': 'Numbers never lie'
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that personality traits are included
    assert 'sarcastic' in prompt.lower()
    assert 'analytical' in prompt.lower()
    assert 'Test Agent' in prompt
    assert 'Numbers never lie' in prompt
    
    print("✓ Prompt includes personality traits")


def test_prompt_assembler_includes_simulation_events():
    """Test that simulation events appear in prompt"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_02',
        'alias': 'Event Aware Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'}
    }
    
    events = [
        "BTC dropped 5% in the last hour",
        "Major whale moved funds to exchange",
        "New DeFi protocol launched"
    ]
    
    prompt = assembler.build(
        agent_config=agent,
        simulation_events=events
    )
    
    # Check that events are included
    assert "BTC dropped 5%" in prompt
    assert "whale" in prompt.lower()
    assert "CURRENT SIMULATION STATE" in prompt or "simulation" in prompt.lower()
    
    print("✓ Prompt includes simulation events")


def test_prompt_assembler_includes_other_agents():
    """Test that other agent posts are included"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_03',
        'alias': 'Social Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'}
    }
    
    other_posts = [
        Tweet(agent_id="agent_trader_01", content="This is a buying opportunity!"),
        Tweet(agent_id="agent_skeptic_02", content="I'm not convinced by this rally"),
        Tweet(agent_id="agent_whale_03", content="Just accumulated more BTC"),
    ]
    
    prompt = assembler.build(
        agent_config=agent,
        recent_agent_posts=other_posts
    )
    
    # Check that other agents are included
    assert "agent_trader_01" in prompt
    assert "agent_skeptic_02" in prompt
    assert "buying opportunity" in prompt.lower()
    assert "OTHER AGENTS" in prompt or "engage with" in prompt.lower()
    
    print("✓ Prompt includes other agent posts")


def test_prompt_assembler_includes_biases_and_weaknesses():
    """Test that biases and weaknesses are included"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_04',
        'alias': 'Biased Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'},
        'biases': ['Confirmation bias', 'Recency bias'],
        'weaknesses': ['Overconfident in predictions', 'Ignores fundamentals']
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that biases and weaknesses are included
    assert 'Confirmation bias' in prompt
    assert 'Recency bias' in prompt
    assert 'Overconfident' in prompt
    assert 'fundamentals' in prompt.lower()
    
    print("✓ Prompt includes biases and weaknesses")


def test_prompt_assembler_includes_origin_story():
    """Test that origin story is included"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_05',
        'alias': 'Story Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'},
        'origin_story': 'Built a following by providing accurate market predictions during the 2021 bull run'
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that origin story is included
    assert '2021 bull run' in prompt
    assert 'accurate market predictions' in prompt.lower() or 'market predictions' in prompt.lower()
    
    print("✓ Prompt includes origin story")


def test_prompt_assembler_includes_skills():
    """Test that skills are included"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_06',
        'alias': 'Skilled Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'},
        'skills': [
            {'name': 'Technical Analysis', 'description': 'Expert in chart patterns'},
            {'name': 'Risk Management', 'description': 'Manages portfolio risk effectively'}
        ]
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that skills are included
    assert 'Technical Analysis' in prompt
    assert 'Risk Management' in prompt
    assert 'chart patterns' in prompt.lower()
    
    print("✓ Prompt includes skills")


def test_prompt_assembler_forbids_generic_phrases():
    """Test that style rules forbid generic phrases"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_07',
        'alias': 'Quality Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'}
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that banned phrases are explicitly forbidden in the prompt
    assert 'to the moon' in prompt.lower() and '✗' in prompt  # Listed as forbidden
    assert 'WAGMI' in prompt and '✗' in prompt  # Listed as forbidden
    assert 'NO generic hype' in prompt or 'avoid' in prompt.lower()
    
    print("✓ Prompt forbids generic phrases")


def test_prompt_assembler_enforces_character_limit():
    """Test that character limit is enforced"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_08',
        'alias': 'Concise Agent',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'}
    }
    
    prompt = assembler.build(agent_config=agent)
    
    # Check that character limit is mentioned
    assert '220' in prompt or '280' in prompt  # Character limit mentioned
    assert 'characters' in prompt.lower() or 'chars' in prompt.lower()
    
    print("✓ Prompt enforces character limit")


def test_prompt_assembler_includes_tool_result():
    """Test that tool results are incorporated"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_09',
        'alias': 'Tool User',
        'classification': 'Test Agent',
        'domain': 'testing',
        'personality': {'description': 'Test agent'}
    }
    
    tool_result = "BTC price: $42,500 USD"
    
    prompt = assembler.build(
        agent_config=agent,
        tool_result=tool_result
    )
    
    # Check that tool result is included
    assert tool_result in prompt
    assert 'data' in prompt.lower() or 'result' in prompt.lower()
    
    print("✓ Prompt includes tool results")


def test_create_simulation_events_from_context():
    """Test event creation from SimulationContext"""
    
    context = SimulationContext()
    context.activity_level = 'high'
    context.sentiment = 'positive'
    context.trending_tokens = ['BTC', 'ETH', 'SOL']
    
    events = create_simulation_events_from_context(context)
    
    # Check that events are created
    assert len(events) > 0
    assert any('high activity' in e.lower() for e in events)
    assert any('bullish' in e.lower() for e in events)
    assert any('BTC' in e for e in events)
    
    print("✓ Simulation events created from context")


def test_prompt_length_reasonable():
    """Test that generated prompts are reasonable length"""
    
    assembler = PromptAssembler()
    
    agent = {
        'id': 'agent_test_10',
        'alias': 'Full Featured Agent',
        'classification': 'Crypto Analyst',
        'domain': 'crypto',
        'personality': {
            'description': 'Data-driven analyst with sharp insights',
            'tone': 'analytical',
            'temperament': 'thoughtful',
            'emotionality': 'low',
            'decision_bias': 'data_driven'
        },
        'biases': ['Confirmation bias', 'Recency bias'],
        'weaknesses': ['Can be overly technical'],
        'origin_story': 'Built following through accurate predictions',
        'skills': [
            {'name': 'Technical Analysis', 'description': 'Expert in charts'}
        ],
        'catchphrase': 'Numbers never lie',
        'posting_style': 'analytical',
        'social_behavior': 'amplifier'
    }
    
    events = ['BTC dropped 5%', 'Whale moved funds']
    posts = [Tweet(agent_id='test', content='Test tweet')]
    
    prompt = assembler.build(
        agent_config=agent,
        simulation_events=events,
        recent_agent_posts=posts
    )
    
    # Prompt should be substantial but not excessive
    assert len(prompt) > 500, "Prompt too short"
    assert len(prompt) < 5000, "Prompt too long"
    
    print(f"✓ Prompt length reasonable: {len(prompt)} chars")


def run_all_tests():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("RUNNING PROMPT ASSEMBLER TESTS")
    print("=" * 70 + "\n")
    
    tests = [
        test_phrase_filter_detects_banned_phrases,
        test_prompt_assembler_includes_personality,
        test_prompt_assembler_includes_simulation_events,
        test_prompt_assembler_includes_other_agents,
        test_prompt_assembler_includes_biases_and_weaknesses,
        test_prompt_assembler_includes_origin_story,
        test_prompt_assembler_includes_skills,
        test_prompt_assembler_forbids_generic_phrases,
        test_prompt_assembler_enforces_character_limit,
        test_prompt_assembler_includes_tool_result,
        test_create_simulation_events_from_context,
        test_prompt_length_reasonable,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ {test.__name__} FAILED: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ {test.__name__} ERROR: {e}")
            failed += 1
    
    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 70 + "\n")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
