"""LLM client for content generation using multiple providers (Groq, Anthropic)."""

import asyncio
import logging
import os
from typing import Dict, Optional

from openai import OpenAI
import backoff

# Import Anthropic with fallback
try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from models.config import LLMConfig


class LLMClient:
    """Client for LLM content generation via multiple providers (Groq, Anthropic)"""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.demo_mode = False
        
        # Initialize provider clients
        self.groq_client = None
        self.anthropic_client = None
        self._init_clients()

    def _init_clients(self):
        """Initialize provider clients"""

        # --- Groq ---
        groq_api_key = self.config.api_key or os.getenv('GROQ_API_KEY')
        if groq_api_key:
            self.groq_client = OpenAI(
                base_url=self.config.base_url,
                api_key=groq_api_key.strip()
            )
            self.logger.info("✅ Groq client initialized")
        else:
            self.logger.info("❌ No Groq API key found")

        # --- Anthropic ---
        if ANTHROPIC_AVAILABLE:
            anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')
            if anthropic_api_key:
                self.anthropic_client = anthropic.Anthropic(
                    api_key=anthropic_api_key.strip()
                )
                self.logger.info("✅ Anthropic client initialized")
            else:
                self.logger.info("❌ No Anthropic API key found")
        else:
            self.logger.warning("Anthropic library not installed. Run: pip install anthropic")

    def _get_provider_from_agent(self, agent: Dict) -> str:
        """Determine which provider to use for the agent with smart fallback"""
        agent_llm = agent.get('llm', {})
        provider = agent_llm.get('provider', 'groq').lower()
        model = agent_llm.get('model', self.config.default_model)
        
        # Auto-detect provider from model name
        if 'claude' in model.lower():
            provider = 'anthropic'
        elif 'gpt' in model.lower():
            # GPT models need OpenAI, fall back to anthropic or groq
            provider = 'anthropic' if self.anthropic_client else 'groq'
        
        # Smart fallback chain: Try preferred provider, then fallback
        if provider == 'anthropic':
            if self.anthropic_client:
                return 'anthropic'
            elif self.groq_client:
                self.logger.warning(f"Anthropic not available, using Groq as fallback")
                return 'groq'
            else:
                self.logger.error("No LLM providers available, using mock")
                return 'mock'
        
        elif provider == 'groq':
            if self.groq_client:
                return 'groq'
            elif self.anthropic_client:
                self.logger.warning(f"Groq not available, using Anthropic as fallback")
                return 'anthropic'
            else:
                self.logger.error("No LLM providers available, using mock")
                return 'mock'
            
        return provider

    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def _generate_with_groq(self, agent: Dict, prompt: str) -> str:
        """Generate content using Groq API via OpenAI SDK"""
        # Get configuration
        agent_llm = agent.get('llm', {})
        model = agent_llm.get('model', self.config.default_model)
        
        # If model is Claude/GPT, use a valid Groq model instead
        if 'claude' in model.lower() or 'gpt' in model.lower():
            model = 'llama-3.3-70b-versatile'
            self.logger.info(f"Using Groq fallback model: {model}")
        
        temperature = agent_llm.get('temperature', self.config.default_temperature)
        max_tokens = agent_llm.get('max_tokens', self.config.default_max_tokens)

        # Get API key
        api_key = self.config.api_key or os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("Groq API key not found")

        api_key = api_key.strip()

        try:
            if not self.groq_client:
                raise ValueError("Groq client not initialized")

            # Make the completion request
            completion = self.groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )

            # Extract and format content
            content = completion.choices[0].message.content.strip()
            max_length = agent.get('constraints', {}).get('max_tweet_length', 280)
            return content[:max_length] if len(content) > max_length else content

        except Exception as e:
            error_message = str(e)
            self.logger.error(f"Groq API error: {error_message}")

            if "401" in error_message:
                raise ValueError(f"Groq authentication failed: {error_message}")
            raise

    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def _generate_with_anthropic(self, agent: Dict, prompt: str) -> str:
        """Generate content using Anthropic API"""
        if not self.anthropic_client:
            raise ValueError("Anthropic client not initialized")
            
        # Get configuration
        agent_llm = agent.get('llm', {})
        model = agent_llm.get('model', 'claude-3-haiku-20240307')
        temperature = agent_llm.get('temperature', self.config.default_temperature)
        max_tokens = agent_llm.get('max_tokens', self.config.default_max_tokens)

        try:
            # Make the completion request
            message = self.anthropic_client.messages.create(
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )

            # Extract and format content
            content = message.content[0].text.strip()
            max_length = agent.get('constraints', {}).get('max_tweet_length', 280)
            return content[:max_length] if len(content) > max_length else content

        except Exception as e:
            error_message = str(e)
            self.logger.error(f"Anthropic API error: {error_message}")

            if "401" in error_message or "authentication" in error_message.lower():
                raise ValueError(f"Anthropic authentication failed: {error_message}")
            raise

    def _generate_mock_content(self, agent: Dict, prompt: str) -> str:
        """Generate mock content based on agent personality (demo mode)"""
        import random
        
        agent_id = agent.get('id', 'unknown')
        
        # Extract agent type from ID (handles formats like agent_tech_guru_71, agent_btc_maxi_10, etc.)
        parts = agent_id.split('_')
        if len(parts) >= 3:
            # Try to match common agent types
            agent_type_str = '_'.join(parts[1:-1])  # Everything between 'agent' and the number
            # Map to known types
            type_mapping = {
                'tech_guru': 'tech_guru',
                'crypto_degen': 'crypto_degen',
                'crypto_analyst': 'crypto_analyst',
                'crypto_trader': 'crypto_trader',
                'crypto_troll': 'crypto_troll',
                'meme_lord': 'meme_lord',
                'contrarian': 'contrarian',
                'influencer': 'influencer',
                'btc_maxi': 'crypto_degen',  # Map BTC maxi to degen
                'stablecoin_specialist': 'crypto_analyst',  # Map to analyst
            }
            agent_type = type_mapping.get(agent_type_str, 'crypto_degen')
        else:
            # Fallback: try to get from agent classification or domain
            classification = agent.get('classification', '').lower()
            domain = agent.get('domain', 'crypto').lower()
            
            if 'tech' in classification or 'tech' in domain:
                agent_type = 'tech_guru'
            elif 'analyst' in classification:
                agent_type = 'crypto_analyst'
            elif 'trader' in classification:
                agent_type = 'crypto_trader'
            else:
                agent_type = 'crypto_degen'
        
        target_assets = agent.get('target_assets', ['BTC', 'ETH', 'SOL'])
        asset = random.choice(target_assets) if target_assets else 'BTC'
        
        # Mock content templates based on agent type
        templates = {
            'crypto_degen': [
                f"{asset} is going to the moon! 🚀",
                f"Diamond hands! {asset} to $100k! 💎",
                f"Just bought more {asset}. This is the way! 🚀",
                f"{asset} breaking resistance! Time to load up! 📈",
                f"WAGMI! {asset} is the future! 🌙"
            ],
            'crypto_analyst': [
                f"Technical analysis shows {asset} is forming a bullish pattern.",
                f"{asset} RSI is at 65, indicating healthy momentum.",
                f"Market structure for {asset} remains intact above key support.",
                f"Volume analysis suggests {asset} is building for a breakout.",
                f"Fibonacci retracement levels for {asset} show strong support."
            ],
            'crypto_trader': [
                f"Scalping {asset} on the 5m chart. Risk management is key.",
                f"Entry: {asset} at support. Stop loss set. Target: +5%",
                f"{asset} showing strong momentum. Adding to position.",
                f"Market volatility in {asset} creating opportunities.",
                f"Position sizing for {asset} based on risk tolerance."
            ],
            'crypto_troll': [
                f"Another {asset} moon boy calling the top. Classic.",
                f"{asset} will dump 50% by next week. Mark my words.",
                f"Everyone's bullish on {asset}. Time to short?",
                f"{asset} hype is getting out of control. Reality check needed.",
                f"Wake up, {asset} holders. This is a bubble."
            ],
            'tech_guru': [
                f"The technology behind {asset} is revolutionary.",
                f"{asset} represents the future of decentralized systems.",
                f"Blockchain innovation in {asset} ecosystem is impressive.",
                f"Technical architecture of {asset} is sound and scalable.",
                f"Open source development in {asset} community is thriving."
            ],
            'meme_lord': [
                f"{asset} memes are getting spicy! 🔥",
                f"Community for {asset} is absolutely wild! 😂",
                f"Viral {asset} content incoming! 📱",
                f"{asset} culture is unmatched! 🎭",
                f"Memes about {asset} are pure gold! 🏆"
            ],
            'contrarian': [
                f"Everyone's bullish on {asset}. I'm skeptical.",
                f"{asset} hype doesn't match the fundamentals.",
                f"Contrarian take: {asset} is overvalued.",
                f"While others FOMO into {asset}, I'm staying cautious.",
                f"{asset} narrative seems too good to be true."
            ],
            'influencer': [
                f"Excited about the {asset} community! Together we rise! 💪",
                f"{asset} represents the future of finance. Join the movement! 🌟",
                f"Building wealth with {asset}. Education is key! 📚",
                f"{asset} community is amazing! Grateful to be part of it! 🙏",
                f"Success with {asset} comes from patience and discipline! ⏰"
            ]
        }
        
        agent_templates = templates.get(agent_type, templates['crypto_degen'])
        content = random.choice(agent_templates)
        
        max_length = agent.get('constraints', {}).get('max_tweet_length', 280)
        return content[:max_length] if len(content) > max_length else content

    async def generate_content_async(self, agent: Dict, prompt: str) -> str:
        """Generate content asynchronously using the appropriate provider or mock content"""
        agent_id = agent.get('id', 'unknown')
        
        # Use mock content if in demo mode or no clients available
        if self.demo_mode or (not self.groq_client and not self.anthropic_client):
            content = self._generate_mock_content(agent, prompt)
            self.logger.info(f"[{agent_id}] Generated mock content (DEMO MODE)")
            return content
        
        provider = self._get_provider_from_agent(agent)

        try:
            # Run in executor to avoid blocking
            loop = asyncio.get_event_loop()
            
            if provider == 'anthropic':
                content = await loop.run_in_executor(
                    None,
                    self._generate_with_anthropic,
                    agent,
                    prompt
                )
            else:  # Default to Groq
                content = await loop.run_in_executor(
                    None,
                    self._generate_with_groq,
                    agent,
                    prompt
                )
            
            self.logger.info(f"[{agent_id}] Generated content using {provider} provider")
            return content
        except Exception as e:
            self.logger.warning(f"[{agent_id}] Failed to generate content with {provider}: {e}, using mock content")
            # Fallback to mock content on error
            return self._generate_mock_content(agent, prompt)

    def validate_api_key(self) -> bool:
        """Validate that at least one provider API key is working, or allow demo mode"""
        # If no clients are initialized, allow demo mode
        if not self.groq_client and not self.anthropic_client:
            self.logger.warning("⚠️  No API keys found - running in DEMO MODE with mock content generation")
            self.demo_mode = True
            return True  # Allow demo mode
        
        groq_valid = False
        anthropic_valid = False
        
        # Test Groq
        if self.groq_client:
            try:
                completion = self.groq_client.chat.completions.create(
                    model=self.config.default_model,
                    messages=[{"role": "user", "content": "test"}],
                    max_tokens=1
                )
                groq_valid = completion.choices[0].message.content is not None
                self.logger.info("✅ Groq API key validation: SUCCESS")
            except Exception as e:
                self.logger.warning(f"❌ Groq API key validation failed: {e}")
        
        # Test Anthropic
        if self.anthropic_client:
            try:
                message = self.anthropic_client.messages.create(
                    model="claude-3-haiku-20240307",
                    max_tokens=1,
                    messages=[{"role": "user", "content": "test"}]
                )
                anthropic_valid = message.content[0].text is not None
                self.logger.info("✅ Anthropic API key validation: SUCCESS")
            except Exception as e:
                self.logger.warning(f"❌ Anthropic API key validation failed: {e}")
        
        if not groq_valid and not anthropic_valid:
            self.logger.warning("⚠️  No valid API keys found - running in DEMO MODE with mock content generation")
            self.demo_mode = True
            return True  # Allow demo mode
            
        self.demo_mode = False
        return True