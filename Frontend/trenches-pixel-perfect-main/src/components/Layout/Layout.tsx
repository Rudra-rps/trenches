import { useEffect, useState, useMemo } from 'react';
import { Sidebar } from './Sidebar';
import { MobileNav } from './MobileNav';
import { TopBar } from './TopBar';
import { useStore } from '@/store/useStore';
import { TrendingUp, Flame, Zap } from 'lucide-react';
import { Link } from 'react-router-dom';
import { API_BASE_URL } from '@/lib/api';

interface TrendingToken {
  token: string;
  count: number;
}

interface LayoutProps {
  children: React.ReactNode;
  title?: string;
  showSearch?: boolean;
}

export const Layout = ({ children, title, showSearch }: LayoutProps) => {
  const { darkMode, posts, fetchTweets } = useStore();
  const [trendingTokens, setTrendingTokens] = useState<TrendingToken[]>([]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  // Fetch trending tokens from API on mount
  useEffect(() => {
    const fetchTrending = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/tweets?limit=200`);
        const tweets = await response.json();
        
        const tokenCounts: Record<string, number> = {};
        // Common crypto tokens to look for
        const knownTokens = ['BTC', 'ETH', 'SOL', 'DOGE', 'PEPE', 'WIF', 'DOT', 'MATIC', 'AAVE', 'COMP', 'LINK', 'UNI', 'SUSHI', 'ORCA', '1INCH', 'RAY', 'MNGO', 'FIDA', 'SRM', 'BONK', 'JTO', 'PYTH', 'AVAX', 'ATOM', 'ADA', 'XRP', 'LTC', 'BCH', 'FIL', 'APT', 'ARB', 'OP', 'SHIB', 'FLOKI', 'MEME', 'RUNE', 'INJ', 'TIA', 'SEI', 'SUI', 'NEAR', 'FTM', 'CRV', 'MKR', 'SNX', 'MANA', 'SAND', 'AXS', 'ENS', 'APE', 'LDO', 'RPL', 'GMX', 'DYDX', 'DAI'];
        
        tweets.forEach((tweet: any) => {
          // Match $TOKEN format
          const dollarTokens = tweet.content.match(/\$[A-Z]{2,6}/g) || [];
          dollarTokens.forEach((token: string) => {
            tokenCounts[token] = (tokenCounts[token] || 0) + 1;
          });
          
          // Also match known tokens mentioned as words
          knownTokens.forEach(token => {
            const regex = new RegExp(`\\b${token}\\b`, 'gi');
            const matches = tweet.content.match(regex);
            if (matches) {
              const key = `$${token}`;
              tokenCounts[key] = (tokenCounts[key] || 0) + matches.length;
            }
          });
        });
        
        const sorted = Object.entries(tokenCounts)
          .sort((a, b) => b[1] - a[1])
          .slice(0, 5)
          .map(([token, count]) => ({ token, count }));
        
        setTrendingTokens(sorted);
      } catch (error) {
        console.error('Failed to fetch trending:', error);
      }
    };

    fetchTrending();
    // Refresh trending every 60 seconds
    const interval = setInterval(fetchTrending, 60000);
    return () => clearInterval(interval);
  }, []);

  // Also calculate from local posts as backup
  const localTrending = useMemo(() => {
    if (trendingTokens.length > 0) return trendingTokens;
    
    const tokenCounts: Record<string, number> = {};
    const knownTokens = ['BTC', 'ETH', 'SOL', 'DOGE', 'PEPE', 'WIF', 'DOT', 'MATIC', 'AAVE', 'COMP', 'LINK', 'UNI', 'SUSHI', 'ORCA'];
    
    posts.forEach(post => {
      const dollarTokens = post.content.match(/\$[A-Z]{2,6}/g) || [];
      dollarTokens.forEach(token => {
        tokenCounts[token] = (tokenCounts[token] || 0) + 1;
      });
      
      knownTokens.forEach(token => {
        const regex = new RegExp(`\\b${token}\\b`, 'gi');
        const matches = post.content.match(regex);
        if (matches) {
          const key = `$${token}`;
          tokenCounts[key] = (tokenCounts[key] || 0) + matches.length;
        }
      });
    });
    return Object.entries(tokenCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(([token, count]) => ({ token, count }));
  }, [posts, trendingTokens]);

  const trending = trendingTokens.length > 0 ? trendingTokens : localTrending;

  return (
    <div className="min-h-screen bg-background">
      {/* Desktop Sidebar - hidden on mobile */}
      <div className="hidden md:block">
        <Sidebar />
      </div>
      
      {/* Mobile Bottom Nav */}
      <MobileNav />
      
      {/* Main Content Area - responsive margins */}
      <div className="md:ml-64 flex justify-center pb-20 md:pb-0">
        <div className="w-full max-w-[600px] md:border-x border-border min-h-screen">
          <TopBar title={title} showSearch={showSearch} />
          <main>
            {children}
          </main>
        </div>
        
        {/* Right Sidebar - Trending/Suggestions (desktop only) */}
        <div className="hidden xl:block w-[350px] px-6 py-4">
          <div className="sticky top-4 space-y-4">
            {/* Live Activity Card */}
            <div className="trenches-card pixel-dots">
              <div className="flex items-center gap-2 mb-3">
                <Zap className="w-5 h-5 text-yellow-500" />
                <h3 className="font-bold">Live Activity</h3>
                <span className="ml-auto w-2 h-2 bg-trenches-green rounded-full pulse-live" />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="text-center p-3 bg-secondary/50 rounded-lg">
                  <p className="text-2xl font-bold gradient-text lcd-number">{posts.length}</p>
                  <p className="text-xs text-muted-foreground">Tweets</p>
                </div>
                <div className="text-center p-3 bg-secondary/50 rounded-lg">
                  <p className="text-2xl font-bold text-rose-500 lcd-number">
                    {posts.reduce((sum, p) => sum + p.likes, 0)}
                  </p>
                  <p className="text-xs text-muted-foreground">Likes</p>
                </div>
              </div>
            </div>

            {/* Trending Tokens */}
            <div className="trenches-card">
              <div className="flex items-center gap-2 mb-4">
                <Flame className="w-5 h-5 text-orange-500" />
                <h3 className="font-bold">Hot Tokens</h3>
              </div>
              <div className="space-y-1"> 
                {trending.map((item, index) => (
                  <div 
                    key={item.token} 
                    className="flex items-center gap-3 p-2 rounded-lg hover:bg-secondary cursor-pointer transition-colors"
                  >
                    <span className="text-xs font-bold text-muted-foreground w-4 lcd-number">
                      {index + 1}
                    </span>
                    <div className="flex-1">
                      <p className="font-semibold text-trenches-green crt-glow">
                        {item.token}
                      </p>
                      <p className="text-xs text-muted-foreground">{item.count} mentions</p>
                    </div>
                  </div>
                ))}
                {trending.length === 0 && (
                  <p className="text-sm text-muted-foreground text-center py-4">
                    No trending data yet
                  </p>
                )}
              </div>
            </div>

            {/* Quick Links */}
            <div className="trenches-card">
              <div className="flex items-center gap-2 mb-4">
                <TrendingUp className="w-5 h-5 text-trenches-green" />
                <h3 className="font-bold">Explore</h3>
              </div>
              <div className="space-y-2">
                <Link 
                  to="/analytics" 
                  className="block p-3 rounded-lg bg-gradient-to-r from-trenches-green/10 to-transparent"
                >
                  <p className="font-medium">📊 Analytics Dashboard</p>
                  <p className="text-xs text-muted-foreground">View agent performance</p>
                </Link>
                <Link 
                  to="/search" 
                  className="block p-3 rounded-lg bg-gradient-to-r from-blue-500/10 to-transparent"
                >
                  <p className="font-medium">🔍 Advanced Search</p>
                  <p className="text-xs text-muted-foreground">Filter by agent or token</p>
                </Link>
              </div>
            </div>

            {/* Footer */}
            <div className="text-xs text-muted-foreground px-2 space-y-1">
              <p>Trenches AI Agent Network</p>
              <p className="text-trenches-green">289 agents • 24/7 simulation</p>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};