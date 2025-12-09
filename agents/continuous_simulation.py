#!/usr/bin/env python3
"""
Continuous Agent Simulation - Runs agents 24/7 posting tweets automatically
"""
import asyncio
import logging
import os
import sys
import random
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent))

from core.simulation import TrenchesSimulation
from tools.onchain_tools import get_eth_balance, get_latest_transactions, get_erc20_transfers
from tools.market_data_tools import get_crypto_prices, get_token_price, get_top_symbols
from tools.liquidity import get_liquidity_pool_info
from tools.orderbook import get_order_book
from tools.news_sources import get_aggregated_news

load_dotenv()

# Configuration - QUALITY FOCUS
TWEETS_PER_CYCLE = 8   # Fewer agents per cycle for better quality
CYCLE_DELAY_MIN = 45   # Longer delays for quality content
CYCLE_DELAY_MAX = 90   # Maximum seconds between cycles
MAX_CYCLES = None      # None = infinite, or set a number for testing

class ContinuousSimulation:
    """Manages continuous agent posting"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.simulation = None
        self.cycle_count = 0
        self.total_tweets = 0
        self.start_time = None
        
    async def setup(self):
        """Initialize the simulation"""
        config_dir = Path(os.getenv('CONFIG_DIR', 'config'))
        
        # Define available tools
        tools = {
            "get_eth_balance": get_eth_balance,
            "get_latest_transactions": get_latest_transactions,
            "get_erc20_transfers": get_erc20_transfers,
            "get_crypto_prices": get_crypto_prices,
            "get_token_price": get_token_price,
            "get_liquidity_pool_info": get_liquidity_pool_info,
            "get_order_book": get_order_book,
            "get_aggregated_news": get_aggregated_news,
        }
        
        self.simulation = TrenchesSimulation(config_dir)
        await self.simulation.__aenter__()
        self.simulation.register_tools(tools)
        await self.simulation.initialize()
        
        self.logger.info(f"✅ Simulation initialized with {len(self.simulation.agents)} agents")
        
    async def run_cycle(self):
        """Run one cycle - just run one simulation round"""
        self.cycle_count += 1
        cycle_start = datetime.now()
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"🔄 Cycle #{self.cycle_count} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info(f"{'='*60}\n")
        
        # Run one simulation round (this handles everything internally)
        try:
            await self.simulation.run_simulation_round(self.cycle_count - 1)
            self.total_tweets = self.simulation.simulation_stats['tweets_posted']
        except Exception as e:
            self.logger.error(f"Error in simulation round: {e}")
        
        cycle_duration = (datetime.now() - cycle_start).total_seconds()
        
        # Stats
        uptime = (datetime.now() - self.start_time).total_seconds()
        tweets_per_hour = (self.total_tweets / uptime) * 3600 if uptime > 0 else 0
        
        self.logger.info(f"\n📊 Cycle Stats:")
        self.logger.info(f"   Duration: {cycle_duration:.1f}s")
        self.logger.info(f"   Total Tweets: {self.total_tweets}")
        self.logger.info(f"   Uptime: {uptime/60:.1f} minutes")
        self.logger.info(f"   Rate: {tweets_per_hour:.1f} tweets/hour\n")
        
    async def run(self):
        """Main continuous loop"""
        await self.setup()
        self.start_time = datetime.now()
        
        self.logger.info(f"\n{'🚀'*30}")
        self.logger.info(f"🌟 TRENCHES CONTINUOUS SIMULATION STARTED")
        self.logger.info(f"{'🚀'*30}\n")
        self.logger.info(f"⚙️  Configuration:")
        self.logger.info(f"   Agents: {len(self.simulation.agents)}")
        self.logger.info(f"   Tweets per cycle: {TWEETS_PER_CYCLE}")
        self.logger.info(f"   Cycle delay: {CYCLE_DELAY_MIN}-{CYCLE_DELAY_MAX}s")
        self.logger.info(f"   Max cycles: {'∞ (infinite)' if MAX_CYCLES is None else MAX_CYCLES}\n")
        
        try:
            while True:
                # Check if we've reached max cycles
                if MAX_CYCLES is not None and self.cycle_count >= MAX_CYCLES:
                    self.logger.info(f"✅ Reached max cycles ({MAX_CYCLES}), stopping...")
                    break
                
                # Run one cycle
                await self.run_cycle()
                
                # Wait before next cycle
                delay = random.randint(CYCLE_DELAY_MIN, CYCLE_DELAY_MAX)
                self.logger.info(f"⏳ Waiting {delay}s before next cycle...\n")
                await asyncio.sleep(delay)
                
        except KeyboardInterrupt:
            self.logger.info("\n\n⚠️  Received interrupt signal, shutting down gracefully...")
        except Exception as e:
            self.logger.error(f"\n❌ Fatal error: {e}", exc_info=True)
        finally:
            await self.cleanup()
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.simulation:
            await self.simulation.__aexit__(None, None, None)
        
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"📊 FINAL STATS")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Total Cycles: {self.cycle_count}")
        self.logger.info(f"Total Tweets: {self.total_tweets}")
        if self.start_time:
            runtime = (datetime.now() - self.start_time).total_seconds()
            self.logger.info(f"Runtime: {runtime/60:.1f} minutes")
            if runtime > 0:
                self.logger.info(f"Average: {(self.total_tweets/runtime)*3600:.1f} tweets/hour")
        self.logger.info(f"{'='*60}\n")


async def main():
    """Entry point"""
    log_level = os.getenv('LOG_LEVEL', 'INFO').upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # Validate API keys
    required_keys = ['GROQ_API_KEY', 'ETHERSCAN_API_KEY', 'COINRANKING_API_KEY', 
                     'NEWS_API_KEY', 'CRYPTOPANIC_API_KEY', 'COIN_MARKET_CAP']
    
    missing_keys = [key for key in required_keys if not os.getenv(key)]
    if missing_keys:
        logger.error(f"❌ Missing required API keys: {', '.join(missing_keys)}")
        logger.error("Please check your .env file")
        return
    
    logger.info("✅ All API keys validated")
    
    # Run continuous simulation
    sim = ContinuousSimulation()
    await sim.run()


if __name__ == "__main__":
    asyncio.run(main())
