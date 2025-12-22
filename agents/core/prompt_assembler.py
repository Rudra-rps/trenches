"""
Advanced Prompt Assembler for generating high-quality, personality-driven agent tweets.

This module creates context-aware prompts that leverage:
- Agent personality traits, biases, and weaknesses
- Origin stories and skills
- Simulation events and context
- Recent agent activity and memory
- Inter-agent interactions
- Strict style rules to avoid generic crypto spam

The goal is to produce human-like, entertaining, insightful tweets that reflect
each agent's unique personality and respond to simulation events.
"""

import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

from models.entities import Tweet, SimulationContext


@dataclass
class PromptComponents:
    """Container for all prompt components"""
    role: str = ""
    personality: str = ""
    biases: str = ""
    origin_story: str = ""
    skills: str = ""
    simulation_context: str = ""
    agent_activity: str = ""
    memory: str = ""
    task: str = ""
    style_rules: str = ""


class PhraseFilter:
    """Filters and detects banned generic crypto phrases"""
    
    # Generic hype phrases to ban
    BANNED_PHRASES = [
        "to the moon",
        "🚀",
        "WAGMI",
        "this is the way",
        "time to load up",
        "diamond hands",
        "💎🙌",
        "wen moon",
        "wen lambo",
        "ngmi",
        "few understand",
        "have fun staying poor",
        "hfsp",
        "not financial advice",
        "nfa",
        "dyor",
        "ser",
    ]
    
    @classmethod
    def contains_banned_phrase(cls, text: str) -> bool:
        """Check if text contains any banned phrases"""
        text_lower = text.lower()
        for phrase in cls.BANNED_PHRASES:
            if phrase.lower() in text_lower:
                return True
        return False
    
    @classmethod
    def get_banned_phrases_in_text(cls, text: str) -> List[str]:
        """Return list of banned phrases found in text"""
        text_lower = text.lower()
        found = []
        for phrase in cls.BANNED_PHRASES:
            if phrase.lower() in text_lower:
                found.append(phrase)
        return found


class PromptAssembler:
    """
    Advanced prompt assembler that creates rich, context-aware prompts
    for agent content generation.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def build(
        self,
        agent_config: Dict[str, Any],
        simulation_events: Optional[List[str]] = None,
        recent_agent_posts: Optional[List[Tweet]] = None,
        agent_memory: Optional[Dict[str, Any]] = None,
        context: Optional[SimulationContext] = None,
        tool_result: Optional[str] = None,
        action_type: str = "tweet"
    ) -> str:
        """
        Build a complete, personality-driven prompt.
        
        Args:
            agent_config: Full agent YAML configuration
            simulation_events: List of recent simulation events
            recent_agent_posts: List of recent tweets from other agents
            agent_memory: Agent's memory/history
            context: SimulationContext object
            tool_result: Result from a tool call (if any)
            action_type: Type of action (tweet, reply, etc.)
        
        Returns:
            Complete prompt string
        """
        components = PromptComponents()
        
        # Build each section
        components.role = self._build_role_block(agent_config)
        components.personality = self._build_personality_block(agent_config)
        components.biases = self._build_biases_block(agent_config)
        components.origin_story = self._build_origin_story_block(agent_config)
        components.skills = self._build_skills_block(agent_config)
        components.simulation_context = self._build_simulation_context_block(
            simulation_events, context
        )
        components.agent_activity = self._build_agent_activity_block(recent_agent_posts)
        components.memory = self._build_memory_block(agent_memory)
        components.task = self._build_task_block(action_type, tool_result, agent_config)
        components.style_rules = self._build_style_rules_block(agent_config)
        
        # Assemble final prompt
        return self._assemble_final_prompt(components)
    
    def _build_role_block(self, agent_config: Dict) -> str:
        """Build the role/identity block"""
        alias = agent_config.get('alias', 'Agent')
        classification = agent_config.get('classification', 'Unknown')
        domain = agent_config.get('domain', 'general')
        agent_id = agent_config.get('id', 'unknown')
        
        return f"""You are {alias} (@{agent_id}), a {classification} agent inside the Trenches Simulation.
Domain: {domain}"""
    
    def _build_personality_block(self, agent_config: Dict) -> str:
        """Build comprehensive personality description"""
        personality = agent_config.get('personality', {})
        
        description = personality.get('description', 'Standard agent personality')
        tone = personality.get('tone', 'neutral')
        temperament = personality.get('temperament', 'neutral')
        emotionality = personality.get('emotionality', 'medium')
        decision_bias = personality.get('decision_bias', 'balanced')
        
        catchphrase = agent_config.get('catchphrase', '')
        
        lines = [
            "[PERSONALITY]",
            description,
            "",
            f"• Tone: {tone}",
            f"• Temperament: {temperament}",
            f"• Emotionality: {emotionality}",
            f"• Decision Style: {decision_bias}",
        ]
        
        if catchphrase:
            lines.append(f"• Catchphrase: \"{catchphrase}\"")
        
        return "\n".join(lines)
    
    def _build_biases_block(self, agent_config: Dict) -> str:
        """Build biases and weaknesses block"""
        biases = agent_config.get('biases', [])
        weaknesses = agent_config.get('weaknesses', [])
        
        if not biases and not weaknesses:
            return ""
        
        lines = ["[COGNITIVE PROFILE]"]
        
        if biases:
            lines.append("Biases:")
            for bias in biases:
                lines.append(f"  • {bias}")
        
        if weaknesses:
            lines.append("Weaknesses:")
            for weakness in weaknesses:
                lines.append(f"  • {weakness}")
        
        return "\n".join(lines)
    
    def _build_origin_story_block(self, agent_config: Dict) -> str:
        """Build origin story block"""
        origin = agent_config.get('origin_story', '')
        
        if not origin:
            return ""
        
        return f"""[ORIGIN STORY]
{origin}"""
    
    def _build_skills_block(self, agent_config: Dict) -> str:
        """Build skills block"""
        skills = agent_config.get('skills', [])
        
        if not skills:
            return ""
        
        lines = ["[SKILLS & EXPERTISE]"]
        for skill in skills:
            if isinstance(skill, dict):
                name = skill.get('name', 'Unknown')
                desc = skill.get('description', '')
                lines.append(f"• {name}: {desc}")
            else:
                lines.append(f"• {skill}")
        
        return "\n".join(lines)
    
    def _build_simulation_context_block(
        self,
        simulation_events: Optional[List[str]],
        context: Optional[SimulationContext]
    ) -> str:
        """Build simulation context with events and market data"""
        lines = ["[CURRENT SIMULATION STATE]"]
        
        # Add simulation events
        if simulation_events and len(simulation_events) > 0:
            lines.append("Recent Events:")
            for event in simulation_events[:5]:  # Max 5 events
                lines.append(f"  • {event}")
        
        # Add context from SimulationContext object
        if context:
            if hasattr(context, 'trending_tokens') and context.trending_tokens:
                lines.append(f"Trending Tokens: {', '.join(context.trending_tokens[:8])}")
            
            if hasattr(context, 'activity_level') and context.activity_level:
                lines.append(f"Activity Level: {context.activity_level}")
            
            if hasattr(context, 'sentiment') and context.sentiment:
                lines.append(f"Market Sentiment: {context.sentiment}")
            
            if hasattr(context, 'time_context') and context.time_context:
                lines.append(f"Time: {context.time_context}")
        
        # If no context available
        if len(lines) == 1:
            lines.append("No recent events available.")
        
        return "\n".join(lines)
    
    def _build_agent_activity_block(
        self,
        recent_agent_posts: Optional[List[Tweet]]
    ) -> str:
        """Build block showing recent posts from other agents"""
        if not recent_agent_posts or len(recent_agent_posts) == 0:
            return ""
        
        lines = ["[OTHER AGENTS IN THE TRENCHES]"]
        
        # Show last 5 posts from other agents
        for tweet in recent_agent_posts[:5]:
            agent_id = tweet.agent_id
            content = tweet.content[:150]  # Truncate long tweets
            lines.append(f"@{agent_id}: \"{content}\"")
        
        lines.append("")
        lines.append("You can engage with, roast, agree with, disagree with, or amplify these agents.")
        
        return "\n".join(lines)
    
    def _build_memory_block(self, agent_memory: Optional[Dict[str, Any]]) -> str:
        """Build memory/history block"""
        if not agent_memory:
            return ""
        
        lines = ["[YOUR MEMORY]"]
        
        # Short-term memory
        if 'short_term' in agent_memory:
            lines.append("Recent interactions:")
            short_term = agent_memory['short_term']
            if isinstance(short_term, list):
                for memory in short_term[:3]:  # Last 3 memories
                    lines.append(f"  • {memory}")
        
        # Long-term memory
        if 'long_term' in agent_memory:
            lines.append("Notable past behavior:")
            long_term = agent_memory['long_term']
            if isinstance(long_term, list):
                for memory in long_term[:2]:  # Top 2 long-term memories
                    lines.append(f"  • {memory}")
        
        return "\n".join(lines)
    
    def _build_task_block(
        self,
        action_type: str,
        tool_result: Optional[str],
        agent_config: Dict
    ) -> str:
        """Build task instructions based on action type"""
        
        # If tool result exists, task is to incorporate it
        if tool_result:
            return f"""[TASK]
You received this data: "{tool_result}"

Now write ONE tweet that:
- Incorporates this data naturally and insightfully
- Shows your unique personality and perspective
- Provides genuine analysis, not just raw numbers
- Sounds like a real human expert, not a bot
- Is engaging and valuable to your followers"""
        
        # Default task based on action type
        if action_type == "reply":
            return """[TASK]
Write ONE reply that:
- Adds meaningful insight to the conversation
- Reflects your personality and expertise
- Shows genuine engagement with the original post
- Provides value through analysis, humor, or perspective"""
        
        # Default: tweet
        return """[TASK]
Write ONE tweet that:
- Reflects your unique personality traits and biases
- References at least one simulation event or market condition
- Provides genuine insight, analysis, humor, or perspective
- Sounds like a real human with opinions and expertise
- Engages authentically with the crypto ecosystem"""
    
    def _build_style_rules_block(self, agent_config: Dict) -> str:
        """Build strict style rules to enforce quality"""
        
        # Get posting style and behavior from config
        posting_style = agent_config.get('posting_style', 'general')
        social_behavior = agent_config.get('social_behavior', 'neutral')
        
        rules = [
            "[STYLE REQUIREMENTS]",
            "✓ Max 220 characters",
            "✓ NO generic hype phrases:",
            "  ✗ \"to the moon\" / \"WAGMI\" / \"This is the way\"",
            "  ✗ \"Time to load up\" / \"Diamond hands\" / \"Few understand\"",
            "  ✗ \"Not financial advice\" / \"DYOR\" / \"Wen moon\"",
            "✓ NO hashtags unless personality specifically uses them",
            "✓ NO excessive emojis (max 1-2 if personality allows)",
            "✓ BE human-like: emotional, witty, dramatic, analytical, or insightful",
            "✓ PROVIDE value: insights, analysis, humor, or genuine perspective",
            f"✓ Style: {posting_style}",
            f"✓ Social behavior: {social_behavior}",
            "",
            "Output ONLY the tweet text. No explanations, no meta-commentary."
        ]
        
        return "\n".join(rules)
    
    def _assemble_final_prompt(self, components: PromptComponents) -> str:
        """Assemble all components into final prompt"""
        sections = []
        
        # Add each non-empty section
        if components.role:
            sections.append(components.role)
        
        if components.personality:
            sections.append(components.personality)
        
        if components.biases:
            sections.append(components.biases)
        
        if components.origin_story:
            sections.append(components.origin_story)
        
        if components.skills:
            sections.append(components.skills)
        
        if components.simulation_context:
            sections.append(components.simulation_context)
        
        if components.agent_activity:
            sections.append(components.agent_activity)
        
        if components.memory:
            sections.append(components.memory)
        
        if components.task:
            sections.append(components.task)
        
        if components.style_rules:
            sections.append(components.style_rules)
        
        # Join with double newlines for readability
        return "\n\n".join(sections)


def create_simulation_events_from_context(
    context: Optional[SimulationContext],
    recent_tweets: Optional[List[Tweet]] = None
) -> List[str]:
    """
    Helper function to create simulation event strings from context.
    
    This converts SimulationContext data into human-readable event descriptions
    that can be included in prompts.
    """
    events = []
    
    if context:
        # Market activity events
        if hasattr(context, 'activity_level'):
            if context.activity_level == 'high':
                events.append("The Trenches are buzzing with high activity")
            elif context.activity_level == 'low':
                events.append("The Trenches are quiet today")
        
        # Sentiment events
        if hasattr(context, 'sentiment'):
            if context.sentiment == 'positive':
                events.append("Sentiment is bullish across the ecosystem")
            elif context.sentiment == 'negative':
                events.append("Fear and uncertainty spreading through the markets")
        
        # Trending token events
        if hasattr(context, 'trending_tokens') and context.trending_tokens:
            top_tokens = context.trending_tokens[:3]
            if top_tokens:
                events.append(f"Agents are talking about: {', '.join(top_tokens)}")
    
    # Recent tweet activity events
    if recent_tweets and len(recent_tweets) > 5:
        events.append(f"{len(recent_tweets)} agents have posted recently")
    
    return events


# Example usage for testing
if __name__ == "__main__":
    # Test the assembler
    assembler = PromptAssembler()
    
    test_agent = {
        'id': 'agent_test_01',
        'alias': 'The Analyst',
        'classification': 'Tech Agent',
        'domain': 'technology',
        'personality': {
            'description': 'A data-driven analyst with sharp insights',
            'tone': 'analytical',
            'temperament': 'thoughtful',
            'emotionality': 'low',
            'decision_bias': 'data_driven'
        },
        'biases': ['Confirmation bias', 'Recency bias'],
        'weaknesses': ['Can be overly technical', 'Slow to adapt to trends'],
        'origin_story': 'Built a following by providing detailed market analysis',
        'skills': [
            {'name': 'Technical Analysis', 'description': 'Expert in chart patterns'},
            {'name': 'Data Interpretation', 'description': 'Processes complex data'}
        ],
        'catchphrase': 'The numbers never lie',
        'posting_style': 'analytical',
        'social_behavior': 'amplifier'
    }
    
    test_events = [
        "BTC dropped 5% in the last hour",
        "Major whale moved 10,000 ETH to exchange",
        "New DeFi protocol launched on Solana"
    ]
    
    test_tweets = [
        Tweet(agent_id="agent_trader_02", content="This dip is a buying opportunity!"),
        Tweet(agent_id="agent_skeptic_05", content="Another day, another rug pull waiting to happen")
    ]
    
    prompt = assembler.build(
        agent_config=test_agent,
        simulation_events=test_events,
        recent_agent_posts=test_tweets,
        action_type="tweet"
    )
    
    print("=" * 80)
    print("GENERATED PROMPT:")
    print("=" * 80)
    print(prompt)
    print("=" * 80)
