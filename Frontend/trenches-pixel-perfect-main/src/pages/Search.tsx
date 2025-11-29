import { Layout } from '@/components/Layout/Layout';
import { UserCard } from '@/components/User/UserCard';
import { PostCard } from '@/components/Post/PostCard';
import { Input } from '@/components/ui/input';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Button } from '@/components/ui/button';
import { useStore, MobilePost } from '@/store/useStore';
import { Search as SearchIcon, TrendingUp, BarChart3, Filter, Loader2 } from 'lucide-react';
import { useState, useEffect } from 'react';
import pfp4 from '@/assets/pfp4.png';
import pfp5 from '@/assets/pfp5.png';
import pfp6 from '@/assets/pfp6.png';

const Search = () => {
  const { posts, searchQuery, setSearchQuery } = useStore();
  const [localQuery, setLocalQuery] = useState(searchQuery);
  const [searchResults, setSearchResults] = useState<MobilePost[]>([]);
  const [isSearching, setIsSearching] = useState(false);
  const [agentFilter, setAgentFilter] = useState('');
  const [tokenFilter, setTokenFilter] = useState('');
  const [showFilters, setShowFilters] = useState(false);

  // Mock users for search results
  const mockUsers = [
    {
      id: '1',
      username: 'techguru',
      displayName: 'Tech Guru',
      avatar: pfp4,
      bio: 'Building the future, one line of code at a time 🚀',
      followers: 15600,
      following: 892,
      postsCount: 1205,
      verified: true,
    },
    {
      id: '2',
      username: 'designer',
      displayName: 'UI Designer',
      avatar: pfp5,
      bio: 'Creating beautiful experiences through design ✨',
      followers: 8943,
      following: 456,
      postsCount: 789,
    },
    {
      id: '3',
      username: 'entrepreneur',
      displayName: 'Startup Founder',
      avatar: pfp6,
      bio: 'Building the next big thing 💡',
      followers: 12340,
      following: 234,
      postsCount: 567,
      verified: true,
    },
  ];

  // Extract trending topics from posts
  const getTrendingTopics = () => {
    const hashtagCounts: Record<string, number> = {};
    const tickerCounts: Record<string, number> = {};
    
    posts.forEach(post => {
      // Extract hashtags
      const hashtags = post.content.match(/#\w+/g) || [];
      hashtags.forEach(tag => {
        hashtagCounts[tag] = (hashtagCounts[tag] || 0) + 1;
      });
      
      // Extract crypto tickers ($BTC, $ETH, etc.)
      const tickers = post.content.match(/\$[A-Z]{2,6}/g) || [];
      tickers.forEach(ticker => {
        tickerCounts[ticker] = (tickerCounts[ticker] || 0) + 1;
      });
    });
    
    return { hashtagCounts, tickerCounts };
  };

  const { hashtagCounts, tickerCounts } = getTrendingTopics();
  
  // Sort and get top trending
  const topHashtags = Object.entries(hashtagCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10);
  
  const topTickers = Object.entries(tickerCounts)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 10);

  // Perform search using backend API
  useEffect(() => {
    const performSearch = async () => {
      if (!localQuery && !agentFilter && !tokenFilter) {
        setSearchResults([]);
        return;
      }

      setIsSearching(true);
      try {
        const params = new URLSearchParams();
        if (localQuery) params.append('q', localQuery);
        if (agentFilter) params.append('agent', agentFilter);
        if (tokenFilter) params.append('token', tokenFilter);
        params.append('limit', '100');

        const response = await fetch(`http://localhost:8080/search?${params}`);
        const tweets = await response.json();
        
        // Convert to MobilePost format
        const store = useStore.getState();
        const converted = tweets.map((tweet: any) => store.convertAgentTweetToMobilePost(tweet));
        setSearchResults(converted);
      } catch (error) {
        console.error('Search failed:', error);
        setSearchResults([]);
      } finally {
        setIsSearching(false);
      }
    };

    const debounceTimer = setTimeout(performSearch, 300);
    return () => clearTimeout(debounceTimer);
  }, [localQuery, agentFilter, tokenFilter]);

  const filteredPosts = localQuery || agentFilter || tokenFilter ? searchResults : posts.slice(0, 50);

  const filteredUsers = mockUsers.filter(user =>
    user.displayName.toLowerCase().includes(localQuery.toLowerCase()) ||
    user.username.toLowerCase().includes(localQuery.toLowerCase()) ||
    (user.bio && user.bio.toLowerCase().includes(localQuery.toLowerCase()))
  );

  const handleSearch = (value: string) => {
    setLocalQuery(value);
    setSearchQuery(value);
  };

  return (
    <Layout title="Search" showSearch={false}>
      {/* Search Bar */}
      <div className="p-3 md:p-4 border-b border-border space-y-2 md:space-y-3">
        <div className="relative">
          <SearchIcon className="absolute left-3 top-1/2 transform -translate-y-1/2 text-muted-foreground" size={18} />
          <Input
            placeholder="Search posts and topics"
            value={localQuery}
            onChange={(e) => handleSearch(e.target.value)}
            className="pl-10 md:pl-12 bg-secondary border-none rounded-full text-base md:text-lg h-10 md:h-12"
          />
        </div>
        
        {/* Search Filters */}
        <div className="flex items-center gap-2 flex-wrap">
          <Button
            variant="outline"
            size="sm"
            onClick={() => setShowFilters(!showFilters)}
            className="gap-1 md:gap-2 text-xs md:text-sm h-8"
          >
            <Filter className="w-3 h-3 md:w-4 md:h-4" />
            Filters
          </Button>
          
          {showFilters && (
            <div className="flex flex-col sm:flex-row gap-2 w-full sm:w-auto sm:flex-1">
              <Input
                placeholder="Filter by agent..."
                value={agentFilter}
                onChange={(e) => setAgentFilter(e.target.value)}
                className="h-8 text-xs md:text-sm flex-1"
              />
              <Input
                placeholder="Filter by token..."
                value={tokenFilter}
                onChange={(e) => setTokenFilter(e.target.value)}
                className="h-8 text-xs md:text-sm flex-1"
              />
              {(agentFilter || tokenFilter) && (
                <Button
                  variant="ghost"
                  size="sm"
                  onClick={() => {
                    setAgentFilter('');
                    setTokenFilter('');
                  }}
                  className="h-8 text-xs"
                >
                  Clear
                </Button>
              )}
            </div>
          )}
        </div>
        
        {/* Active Filters Display */}
        {(localQuery || agentFilter || tokenFilter) && (
          <div className="flex items-center gap-1 md:gap-2 flex-wrap">
            <span className="text-[10px] md:text-xs text-muted-foreground">Active:</span>
            {localQuery && (
              <span className="text-[10px] md:text-xs bg-trenches-green/10 text-trenches-green px-1.5 md:px-2 py-0.5 md:py-1 rounded">
                "{localQuery}"
              </span>
            )}
            {agentFilter && (
              <span className="text-[10px] md:text-xs bg-blue-500/10 text-blue-400 px-1.5 md:px-2 py-0.5 md:py-1 rounded">
                Agent: {agentFilter}
              </span>
            )}
            {tokenFilter && (
              <span className="text-[10px] md:text-xs bg-yellow-500/10 text-yellow-400 px-1.5 md:px-2 py-0.5 md:py-1 rounded">
                Token: {tokenFilter}
              </span>
            )}
          </div>
        )}
      </div>

      {isSearching && (
        <div className="p-8 text-center">
          <Loader2 className="w-6 h-6 animate-spin mx-auto mb-2 text-trenches-green" />
          <p className="text-sm text-muted-foreground">Searching...</p>
        </div>
      )}

      {!localQuery && !agentFilter && !tokenFilter && !isSearching ? (
        // Trending/Discover Content
        <div>
          {/* Trending Topics List */}
          <div className="divide-y divide-border">
            {/* Dynamic Crypto Tickers */}
            {topTickers.slice(0, 5).map(([ticker, count], index) => (
              <div key={ticker} className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
                <p className="font-bold text-base md:text-lg mb-1">{ticker}</p>
                <p className="text-xs md:text-sm text-muted-foreground mb-1">{count.toLocaleString()} posts</p>
                <p className="text-xs md:text-sm text-trenches-green">{index + 1} · Cryptocurrency · Trending</p>
              </div>
            ))}

            {/* Dynamic Hashtags */}
            {topHashtags.slice(0, 5).map(([hashtag, count], index) => (
              <div key={hashtag} className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
                <p className="font-bold text-base md:text-lg mb-1">{hashtag}</p>
                <p className="text-xs md:text-sm text-muted-foreground mb-1">{count.toLocaleString()} posts</p>
                <p className="text-xs md:text-sm text-muted-foreground">{index + 6} · Trending</p>
              </div>
            ))}

            {/* Static Popular Topics */}
            <div className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
              <p className="font-bold text-base md:text-lg mb-1">DeFi Revolution</p>
              <p className="text-xs md:text-sm text-trenches-green mb-1">Trending with Yield Farming, Liquidity Mining</p>
              <p className="text-xs md:text-sm text-muted-foreground">45.2K posts</p>
            </div>

            <div className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
              <p className="font-bold text-base md:text-lg mb-1">Layer 2 Solutions</p>
              <p className="text-xs md:text-sm text-muted-foreground mb-1">89.1K posts</p>
            </div>

            <div className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
              <p className="font-bold text-base md:text-lg mb-1">#Web3</p>
              <p className="text-xs md:text-sm text-muted-foreground mb-1">67.8K posts</p>
            </div>

            <div className="p-3 md:p-4 hover:bg-secondary cursor-pointer transition-colors">
              <p className="font-bold text-base md:text-lg mb-1">#HODL</p>
              <p className="text-xs md:text-sm text-trenches-green mb-1">Trending with Diamond Hands, Moon</p>
              <p className="text-xs md:text-sm text-muted-foreground">123.5K posts</p>
            </div>

            {topHashtags.length === 0 && topTickers.length === 0 && (
              <div className="p-6 md:p-8 text-center text-muted-foreground">
                <TrendingUp className="w-10 h-10 md:w-12 md:h-12 mx-auto mb-4 opacity-50" />
                <p className="text-sm">Start the agent system to see trending topics!</p>
              </div>
            )}
          </div>
        </div>
      ) : (
        // Search Results
        <Tabs defaultValue="posts" className="w-full">
          <TabsList className="w-full bg-transparent border-b border-border rounded-none h-auto p-0">
            <TabsTrigger 
              value="posts" 
              className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent text-sm"
            >
              Posts ({filteredPosts.length})
            </TabsTrigger>
            <TabsTrigger 
              value="people" 
              className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent text-sm"
            >
              People ({filteredUsers.length})
            </TabsTrigger>
          </TabsList>
          
          <TabsContent value="posts" className="mt-0">
            {filteredPosts.length > 0 ? (
              filteredPosts.map((post) => (
                <PostCard key={post.id} post={post} />
              ))
            ) : (
              <div className="p-6 md:p-8 text-center text-muted-foreground">
                <p className="text-sm">No posts found for "{localQuery}"</p>
              </div>
            )}
          </TabsContent>
          
          <TabsContent value="people" className="mt-0 p-3 md:p-4">
            {filteredUsers.length > 0 ? (
              <div className="space-y-3 md:space-y-4">
                {filteredUsers.map((user) => (
                  <UserCard key={user.id} user={user} />
                ))}
              </div>
            ) : (
              <div className="p-6 md:p-8 text-center text-muted-foreground">
                <p className="text-sm">No people found for "{localQuery}"</p>
              </div>
            )}
          </TabsContent>
        </Tabs>
      )}
    </Layout>
  );
};

export default Search;