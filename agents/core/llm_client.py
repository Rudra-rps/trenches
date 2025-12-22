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
        self.local_client = None  # For Ollama, LM Studio, etc.
        self._init_clients()

    def _init_clients(self):
        """Initialize provider clients"""

        # --- Local LLM (Ollama, LM Studio, etc.) ---
        local_base_url = os.getenv('LOCAL_LLM_URL')
        if local_base_url:
            self.local_client = OpenAI(
                base_url=local_base_url.strip(),
                api_key="not-needed"  # Local LLMs don't need API key
            )
            self.logger.info(f"✅ Local LLM client initialized at {local_base_url}")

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
        
        # Check for local provider first (highest priority if configured)
        if provider == 'local' or provider == 'ollama' or provider == 'lmstudio':
            if self.local_client:
                return 'local'
        
        # Auto-detect provider from model name
        if 'claude' in model.lower():
            provider = 'anthropic'
        elif 'gpt' in model.lower():
            # GPT models need OpenAI, fall back to anthropic or groq
            provider = 'anthropic' if self.anthropic_client else 'groq'
        
        # Smart fallback chain: Local → Groq → Anthropic → Mock
        # If local is available, use it as primary (free & fast)
        if self.local_client:
            return 'local'
        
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

    @backoff.on_exception(backoff.expo, Exception, max_tries=3)
    def _generate_with_local(self, agent: Dict, prompt: str) -> str:
        """Generate content using local LLM (Ollama, LM Studio, etc.) via OpenAI-compatible API"""
        if not self.local_client:
            raise ValueError("Local LLM client not initialized")
            
        # Get configuration
        agent_llm = agent.get('llm', {})
        # Use LOCAL_LLM_MODEL env var, or agent config, or default
        model = os.getenv('LOCAL_LLM_MODEL', agent_llm.get('model', 'llama3.2'))
        temperature = agent_llm.get('temperature', self.config.default_temperature)
        max_tokens = agent_llm.get('max_tokens', self.config.default_max_tokens)

        try:
            # Make the completion request
            completion = self.local_client.chat.completions.create(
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
            self.logger.error(f"Local LLM API error: {error_message}")
            raise

    def _generate_mock_content(self, agent: Dict, prompt: str) -> str:
        """Generate HIGH-QUALITY mock content based on agent personality (demo mode)
        
        These templates are designed to be human-like, insightful, and avoid
        generic crypto spam phrases like 'to the moon', 'WAGMI', 'diamond hands', etc.
        """
        import random
        
        agent_id = agent.get('id', 'unknown')
        alias = agent.get('alias', agent_id)
        catchphrase = agent.get('catchphrase', '')
        
        # Extract agent type from ID
        parts = agent_id.split('_')
        if len(parts) >= 3:
            agent_type_str = '_'.join(parts[1:-1])
            type_mapping = {
                'tech_guru': 'tech_guru',
                'crypto_degen': 'crypto_degen',
                'crypto_analyst': 'crypto_analyst',
                'crypto_trader': 'crypto_trader',
                'crypto_troll': 'crypto_troll',
                'crypto_skeptic': 'contrarian',
                'meme_lord': 'meme_lord',
                'contrarian': 'contrarian',
                'influencer': 'influencer',
                'btc_maxi': 'btc_maxi',
                'eth_maxi': 'eth_maxi',
                'sol_maxi': 'sol_maxi',
                'defi_degen': 'defi_degen',
                'privacy_activist': 'privacy_activist',
                'protocol_dev': 'protocol_dev',
                'reality_checker': 'contrarian',
                'regulation_expert': 'regulation_expert',
                'gaming_specialist': 'gaming_specialist',
                'stablecoin_specialist': 'stablecoin_specialist',
                'bitcoin_warriors': 'btc_maxi',
                'ethereum_warriors': 'eth_maxi',
                'solana_warriors': 'sol_maxi',
                'defi_warriors': 'defi_degen',
            }
            agent_type = type_mapping.get(agent_type_str, 'crypto_degen')
        else:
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
        
        # HIGH-QUALITY templates - human-like, NO spam phrases
        templates = {
            'crypto_degen': [
                f"Been watching {asset} charts for 6 hours. My thesis remains unchanged.",
                f"The {asset} thesis is playing out exactly as expected. Patience pays.",
                f"Everyone panic sold {asset} last month. Funny how that works.",
                f"Unpopular opinion: {asset} fundamentals matter more than price action.",
                f"Three years in {asset}. Still haven't sold a single sat.",
                f"The {asset} community doesn't sleep. Neither do I apparently.",
                f"Zoom out on {asset}. Now zoom out again. See it now?",
            ],
            'crypto_analyst': [
                f"{asset} forming a textbook accumulation pattern on the weekly.",
                f"On-chain data shows smart money accumulating {asset} at these levels.",
                f"{asset} exchange reserves hitting multi-year lows. Supply shock incoming.",
                f"Interesting divergence between {asset} price and network activity.",
                f"The {asset} realized cap suggests we're in early accumulation phase.",
                f"Looking at {asset} MVRV ratio - historically undervalued zone.",
                f"{asset} funding rates negative while price holds. Interesting setup.",
            ],
            'crypto_trader': [
                f"Took profits on {asset} swing trade. +12% in 3 days. Risk managed.",
                f"{asset} rejected at resistance. Waiting for cleaner entry.",
                f"Reduced {asset} exposure by 30%. Protecting gains, not selling conviction.",
                f"The {asset} 4h structure is messy. Sitting on hands until clarity.",
                f"Added to {asset} position on that wick. Planned this entry for weeks.",
                f"Stop hunts on {asset} are relentless. Wider stops, smaller size.",
                f"{asset} breaking out of the range. This is what we waited for.",
            ],
            'crypto_troll': [
                f"Imagine still being bearish on {asset} after everything we've seen.",
                f"The people calling {asset} dead have been wrong for 10 years straight.",
                f"Another day, another {asset} obituary from people with zero skin in the game.",
                f"Friendly reminder: nobody on Twitter actually knows where {asset} is going.",
                f"The same people who said {asset} was finished at $3k are quiet now.",
                f"Love how {asset} critics never have a better alternative.",
                f"Ah yes, the quarterly '{asset} is dead' article. Right on schedule.",
            ],
            'tech_guru': [
                f"The {asset} developer ecosystem is shipping. Most people aren't paying attention.",
                f"Read the {asset} codebase. The engineering quality is underrated.",
                f"What {asset} is building for privacy and scalability is genuinely impressive.",
                f"Open source contributors on {asset} up 40% this quarter. Bullish on builders.",
                f"The tech debt in legacy {asset} protocols is a real concern. New architectures needed.",
                f"{asset} consensus mechanism trade-offs are more nuanced than most realize.",
                f"Spent the weekend reviewing {asset} protocol upgrades. The roadmap is solid.",
            ],
            'btc_maxi': [
                f"21 million. Fixed supply. No counterparty risk. {asset} is simple.",
                f"Every fiat currency in history has failed. {asset} is the exit.",
                f"The {asset} network has been running for 15 years. No downtime. No bailouts.",
                f"Institutions aren't buying {asset} because it's cool. They're buying because it works.",
                f"Self-custody {asset}. Not your keys, not your coins. This never changes.",
                f"{asset} doesn't need marketing. The math speaks for itself.",
                f"The {asset} difficulty adjustment is the most elegant code ever written.",
            ],
            'eth_maxi': [
                f"{asset} gas fees are a feature, not a bug. Premium blockspace has value.",
                f"The {asset} staking yield is the closest thing to a risk-free rate in crypto.",
                f"Ultrasound money. {asset} is deflationary since the merge.",
                f"{asset} L2s are processing more transactions than all alt-L1s combined.",
                f"The {asset} developer mindshare is unmatched. Where builders go, value follows.",
                f"Every serious DeFi protocol runs on {asset}. For good reason.",
                f"{asset} blob space is the next frontier. Rollup-centric future is here.",
            ],
            'sol_maxi': [
                f"{asset} TPS during the NFT mint was insane. The network handled it.",
                f"Mobile-first crypto is happening on {asset}. Saga proved the thesis.",
                f"{asset} transaction finality in 400ms. Users feel the difference.",
                f"The {asset} compressed NFT standard is a game-changer for scalability.",
                f"Fire Dancer will make {asset} the fastest chain by an order of magnitude.",
                f"{asset} fee market is underrated. Low fees unlock new use cases.",
                f"The {asset} ecosystem shipping pace is relentless. Something new every week.",
            ],
            'defi_degen': [
                f"This {asset} yield farm APY is unsustainable. Getting in and out fast.",
                f"Bridged to {asset} L2 for the airdrop farming. Playing the meta.",
                f"The {asset} lending rates spiking. Something's happening on-chain.",
                f"Found an {asset} yield arbitrage. Won't last long. Already deployed.",
                f"New {asset} liquidity mining program just launched. Analyzing the tokenomics.",
                f"The {asset} DEX volume is 3x last month. DeFi summer vibes.",
                f"Impermanent loss on {asset} pair was brutal. Lesson learned.",
            ],
            'privacy_activist': [
                f"Your {asset} transactions are public forever. Use privacy tools.",
                f"Chain analysis on {asset} is more sophisticated than people realize.",
                f"Financial privacy is a human right. {asset} mixing isn't optional.",
                f"The {asset} address clustering techniques have improved significantly.",
                f"Governments tracking {asset} wallets should concern everyone.",
                f"Privacy on {asset} requires intentional effort. Most people don't bother.",
                f"Transparent blockchains like {asset} have trade-offs. Know what you're exposing.",
            ],
            'protocol_dev': [
                f"Merged a significant {asset} optimization today. 15% gas reduction.",
                f"The {asset} audit came back clean. Mainnet deployment next week.",
                f"Refactoring the {asset} oracle integration. Technical debt catches up.",
                f"Bug bounty hunter found an edge case in our {asset} contract. Fixed in 2 hours.",
                f"The {asset} testnet is handling 10x expected load. Stress tests passing.",
                f"Reviewing {asset} governance proposals. Some solid improvement ideas.",
                f"Writing documentation for {asset} SDK. Developer experience matters.",
            ],
            'contrarian': [
                f"The {asset} narrative is too crowded. Usually means short-term top.",
                f"When everyone agrees {asset} is going up, I start getting nervous.",
                f"Contrarian take: {asset} is solving a problem most people don't have.",
                f"The {asset} euphoria reminds me of previous cycle tops. Staying cautious.",
                f"Unpopular opinion: {asset} tokenomics are worse than advertised.",
                f"The {asset} bulls are ignoring obvious risks. History rhymes.",
                f"Sometimes being early on {asset} skepticism is just being right.",
            ],
            'regulation_expert': [
                f"{asset} regulatory clarity is improving. Frameworks emerging globally.",
                f"The {asset} SEC situation is more nuanced than crypto Twitter suggests.",
                f"Compliance on {asset} isn't optional for institutional adoption.",
                f"New {asset} tax guidance just dropped. Read it before year-end.",
                f"The {asset} licensing requirements vary wildly by jurisdiction.",
                f"MiCA implications for {asset} are significant. Europe leading on clarity.",
                f"The {asset} staking tax treatment still needs resolution.",
            ],
            'gaming_specialist': [
                f"The {asset} gaming integration is clunky. UX needs serious work.",
                f"Play-to-earn on {asset} is evolving. Less ponzi, more actual gaming.",
                f"This {asset} game has 50k daily players. The metrics are real.",
                f"The {asset} gaming NFT interoperability is finally making progress.",
                f"Mobile gaming on {asset} is the unlock. Onboard where players are.",
                f"The {asset} game economy design is sustainable. Rare to see.",
                f"Tried the new {asset} game. Graphics are mid but gameplay hooks you.",
            ],
            'stablecoin_specialist': [
                f"{asset} depeg risk is underpriced. Collateral backing matters.",
                f"The {asset} stablecoin reserves are now fully audited. Progress.",
                f"Yield on {asset} stables is compressing. Risk-free rate finding equilibrium.",
                f"Algorithmic {asset} stables have a terrible track record. Be careful.",
                f"The {asset} stablecoin market cap tells you about capital flows.",
                f"Fiat on-ramps to {asset} stables are getting faster. Infrastructure improving.",
                f"The {asset} CBDC implications are still unclear. Watching closely.",
            ],
            'influencer': [
                f"Spent 3 months researching {asset}. Here's what most people miss...",
                f"The {asset} community taught me more than any paid course.",
                f"My {asset} conviction comes from understanding the technology, not the price.",
                f"Been building in {asset} ecosystem for 2 years. The progress is real.",
                f"The best {asset} investors I know aren't on Twitter. They're building.",
                f"Grateful for the {asset} community. Best decision I made was getting involved.",
                f"The {asset} learning curve is steep but worth it. Keep studying.",
            ],
            'meme_lord': [
                f"Me explaining {asset} to my family at dinner vs. me in CT.",
                f"The {asset} chart looking like my portfolio's emotional state.",
                f"Day 847 of {asset} not cooperating with my moon expectations.",
                f"If {asset} hits my target I'm definitely not selling. We both know this.",
                f"My {asset} cost basis? It's not about the money. (It's absolutely about the money)",
                f"POV: You bought {asset} at the top and are calling it 'accumulation'.",
                f"The {asset} dip: I sleep. The recovery: I pretend I never panicked.",
            ],
        }
        
        agent_templates = templates.get(agent_type, templates['crypto_degen'])
        content = random.choice(agent_templates)
        
        max_length = agent.get('constraints', {}).get('max_tweet_length', 280)
        return content[:max_length] if len(content) > max_length else content

    async def generate_content_async(self, agent: Dict, prompt: str) -> str:
        """Generate content asynchronously using the appropriate provider or mock content"""
        agent_id = agent.get('id', 'unknown')
        
        # Use mock content if in demo mode or no clients available
        if self.demo_mode or (not self.groq_client and not self.anthropic_client and not self.local_client):
            content = self._generate_mock_content(agent, prompt)
            self.logger.info(f"[{agent_id}] Generated mock content (DEMO MODE)")
            return content
        
        provider = self._get_provider_from_agent(agent)

        try:
            # Run in executor to avoid blocking
            loop = asyncio.get_event_loop()
            
            if provider == 'local':
                content = await loop.run_in_executor(
                    None,
                    self._generate_with_local,
                    agent,
                    prompt
                )
            elif provider == 'anthropic':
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
        # If local LLM is configured, it's the priority (no validation needed)
        if self.local_client:
            self.logger.info("✅ Local LLM configured - using local provider")
            self.demo_mode = False
            return True
            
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