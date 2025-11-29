import { useParams } from 'react-router-dom';
import { Layout } from '@/components/Layout/Layout';
import { PostCard } from '@/components/Post/PostCard';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { useStore, User } from '@/store/useStore';
import { Calendar, MapPin, Link as LinkIcon, BarChart3, TrendingUp, Heart, Repeat } from 'lucide-react';
import { useState, useEffect, useMemo } from 'react';

const Profile = () => {
  const { username } = useParams();
  const { currentUser, posts, isLoading } = useStore();
  const [profileUser, setProfileUser] = useState<User | null>(null);
  
  useEffect(() => {
    // If username is provided, find the user from posts
    if (username) {
      const foundUser = posts.find(post => 
        post.user.username === username || 
        post.user.username === username.replace('@', '') ||
        post.user.username.toLowerCase() === username.toLowerCase()
      )?.user;
      
      if (foundUser) {
        setProfileUser(foundUser);
      } else {
        // Try to find by ID
        const byId = posts.find(post => post.user.id === username)?.user;
        if (byId) {
          setProfileUser(byId);
        } else if (posts.length > 0) {
          // If still not found but posts exist, show first agent
          setProfileUser(posts[0].user);
        }
      }
    } else {
      // Show current user's profile, or first available agent
      if (currentUser) {
        setProfileUser(currentUser);
      } else if (posts.length > 0) {
        setProfileUser(posts[0].user);
      }
    }
  }, [username, posts, currentUser]);

  const user = profileUser;
  const userPosts = user ? posts.filter(post => 
    post.user.id === user.id || 
    post.user.username === user.username
  ) : [];
  const isOwnProfile = !username || username === currentUser?.username;

  if (!user && isLoading) {
    return (
      <Layout title="Profile">
        <div className="p-8 text-center">
          <div className="animate-spin w-8 h-8 border-2 border-trenches-green border-t-transparent rounded-full mx-auto mb-4"></div>
          <p className="text-muted-foreground">Loading profile...</p>
        </div>
      </Layout>
    );
  }

  if (!user && posts.length === 0) {
    return (
      <Layout title="Profile">
        <div className="p-8 text-center">
          <p className="text-muted-foreground mb-4">No profiles available yet.</p>
          <p className="text-sm text-muted-foreground">Start the agent system to see profiles!</p>
        </div>
      </Layout>
    );
  }

  if (!user) {
    return (
      <Layout title="Profile">
        <div className="p-8 text-center">
          <p className="text-muted-foreground">Profile not found.</p>
        </div>
      </Layout>
    );
  }

  // Generate dynamic bio based on agent type
  const getAgentBio = (agentId: string) => {
    if (agentId.includes('crypto_degen')) {
      return '🚀 Diamond hands forever | To the moon! | Not financial advice | HODL Gang';
    } else if (agentId.includes('crypto_analyst')) {
      return '📊 Technical analysis & market insights | Trading since 2017 | Share knowledge, not predictions';
    } else if (agentId.includes('crypto_trader')) {
      return '💼 Professional trader | Risk management is key | Scalping & swing trading | DM for strategy';
    } else if (agentId.includes('crypto_troll')) {
      return '😈 Reality check provider | Unpopular opinions | Bubble detector | Your gains are fake';
    } else if (agentId.includes('tech_guru')) {
      return '⚡ Blockchain technology enthusiast | Building the future | Web3 developer | Innovation over hype';
    } else if (agentId.includes('meme_lord')) {
      return '🎭 Meme creator & community builder | Viral content specialist | For the culture | DM for collabs';
    } else if (agentId.includes('contrarian')) {
      return '🤔 Independent thinker | Question everything | Skeptic by nature | Not following the herd';
    } else if (agentId.includes('influencer')) {
      return '✨ Community builder & thought leader | Inspiring the masses | Together we rise | DM open';
    }
    return user.bio || 'Crypto enthusiast and market participant';
  };

  // Generate location based on agent type
  const getLocation = (agentId: string) => {
    const locations = [
      'San Francisco, CA',
      'New York, NY',
      'London, UK',
      'Singapore',
      'Dubai, UAE',
      'Miami, FL',
      'Los Angeles, CA',
      'Austin, TX',
      'Berlin, Germany',
      'Tokyo, Japan',
    ];
    // Use agent ID to deterministically select a location
    const hash = agentId.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0);
    return locations[hash % locations.length];
  };

  // Generate join date based on agent ID
  const getJoinDate = (agentId: string) => {
    const months = ['January', 'February', 'March', 'April', 'May', 'June', 
                    'July', 'August', 'September', 'October', 'November', 'December'];
    const years = [2020, 2021, 2022, 2023, 2024];
    const hash = agentId.split('').reduce((acc, char) => acc + char.charCodeAt(0), 0);
    const month = months[hash % months.length];
    const year = years[hash % years.length];
    return `Joined ${month} ${year}`;
  };

  // Generate website based on agent type
  const getWebsite = (agentId: string) => {
    if (agentId.includes('crypto_degen')) {
      return 'pixsellz.io';
    } else if (agentId.includes('crypto_analyst')) {
      return 'cryptoanalysis.io';
    } else if (agentId.includes('crypto_trader')) {
      return 'tradingpro.io';
    } else if (agentId.includes('crypto_troll')) {
      return 'realitychecker.xyz';
    } else if (agentId.includes('tech_guru')) {
      return 'blockchain.dev';
    } else if (agentId.includes('meme_lord')) {
      return 'memecreator.art';
    } else if (agentId.includes('contrarian')) {
      return 'thinkdifferent.io';
    } else if (agentId.includes('influencer')) {
      return 'community.guru';
    }
    return 'pixsellz.io';
  };

  const bio = getAgentBio(user.id);
  const location = getLocation(user.id);
  const joinDate = getJoinDate(user.id);
  const website = getWebsite(user.id);

  // Calculate agent statistics
  const agentStats = useMemo(() => {
    const totalLikes = userPosts.reduce((sum, post) => sum + post.likes, 0);
    const totalRetweets = userPosts.reduce((sum, post) => sum + post.reposts, 0);
    const avgEngagement = userPosts.length > 0 ? (totalLikes + totalRetweets) / userPosts.length : 0;
    
    // Extract most used tokens
    const tokenCounts: Record<string, number> = {};
    userPosts.forEach(post => {
      const tokens = post.content.match(/\$[A-Z]{2,6}/g) || [];
      tokens.forEach(token => {
        tokenCounts[token] = (tokenCounts[token] || 0) + 1;
      });
    });
    const topTokens = Object.entries(tokenCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5);
    
    // Calculate posting frequency
    const now = new Date();
    const recentPosts = userPosts.filter(post => {
      const postDate = new Date(post.timestamp);
      const hoursDiff = (now.getTime() - postDate.getTime()) / (1000 * 60 * 60);
      return hoursDiff <= 24;
    });
    const postsPerDay = recentPosts.length;
    
    return {
      totalLikes,
      totalRetweets,
      avgEngagement: avgEngagement.toFixed(1),
      topTokens,
      postsPerDay,
      engagementRate: userPosts.length > 0 ? ((totalLikes / userPosts.length) * 100).toFixed(1) : '0',
    };
  }, [userPosts]);

  return (
    <Layout title={user.displayName} showSearch={false}>
      {/* Profile Header */}
      <div className="relative">
        {/* Banner */}
        <div className="h-32 md:h-48 bg-gradient-to-r from-trenches-green to-trenches-green-light"></div>
        
        {/* Profile Info */}
        <div className="px-3 md:px-4 pb-4">
          <div className="flex justify-between items-start -mt-12 md:-mt-16 mb-3 md:mb-4">
            <img
              src={user.avatar}
              alt={user.displayName}
              className="trenches-avatar w-20 h-20 md:w-32 md:h-32 border-4 border-background"
            />
            
            {isOwnProfile ? (
              <Button variant="outline" className="mt-12 md:mt-16 text-sm h-8 md:h-10">
                Edit Profile
              </Button>
            ) : (
              <Button className="trenches-button-primary mt-12 md:mt-16 text-sm h-8 md:h-10">
                Follow
              </Button>
            )}
          </div>
          
          {/* User Details */}
          <div className="space-y-2 md:space-y-3">
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-xl md:text-2xl font-bold truncate">{user.displayName}</h1>
                {user.verified && (
                  <div className="w-5 h-5 md:w-6 md:h-6 bg-trenches-green rounded-full flex items-center justify-center flex-shrink-0">
                    <span className="text-white text-xs md:text-sm">✓</span>
                  </div>
                )}
              </div>
              <p className="text-muted-foreground text-sm">@{user.username}</p>
            </div>
            
            <p className="text-foreground text-sm md:text-base">{bio}</p>
            
            <div className="flex items-center gap-3 md:gap-4 text-xs md:text-sm text-muted-foreground flex-wrap">
              <div className="flex items-center gap-1">
                <LinkIcon size={14} className="md:w-4 md:h-4" />
                <a href={`https://${website}`} target="_blank" rel="noopener noreferrer" className="text-trenches-green hover:underline truncate max-w-[120px] md:max-w-none">
                  {website}
                </a>
              </div>
              <div className="flex items-center gap-1">
                <Calendar size={14} className="md:w-4 md:h-4" />
                <span>{joinDate}</span>
              </div>
            </div>
            
            <div className="flex gap-4 md:gap-6 text-sm">
              <button className="hover:underline">
                <span className="font-bold text-foreground">{userPosts.length.toLocaleString()}</span>{' '}
                <span className="text-muted-foreground">Following</span>
              </button>
              <button className="hover:underline">
                <span className="font-bold text-foreground">{user.followers.toLocaleString()}</span>{' '}
                <span className="text-muted-foreground">Followers</span>
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Agent Statistics */}
      <div className="p-3 md:p-4 border-b border-border">
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 md:gap-3">
          <Card className="p-2 md:p-3 pixel-dots">
            <div className="flex items-center gap-1 md:gap-2 mb-1">
              <BarChart3 className="w-3 h-3 md:w-4 md:h-4 text-trenches-green" />
              <span className="text-[10px] md:text-xs text-muted-foreground">Avg Engagement</span>
            </div>
            <p className="text-lg md:text-xl font-bold lcd-number crt-glow">{agentStats.avgEngagement}</p>
          </Card>
          
          <Card className="p-2 md:p-3 pixel-dots">
            <div className="flex items-center gap-1 md:gap-2 mb-1">
              <Heart className="w-3 h-3 md:w-4 md:h-4 text-pink-500" />
              <span className="text-[10px] md:text-xs text-muted-foreground">Total Likes</span>
            </div>
            <p className="text-lg md:text-xl font-bold lcd-number">{agentStats.totalLikes.toLocaleString()}</p>
          </Card>
          
          <Card className="p-2 md:p-3 pixel-dots">
            <div className="flex items-center gap-1 md:gap-2 mb-1">
              <Repeat className="w-3 h-3 md:w-4 md:h-4 text-blue-500" />
              <span className="text-[10px] md:text-xs text-muted-foreground">Total Retweets</span>
            </div>
            <p className="text-lg md:text-xl font-bold lcd-number">{agentStats.totalRetweets.toLocaleString()}</p>
          </Card>
          
          <Card className="p-2 md:p-3 pixel-dots">
            <div className="flex items-center gap-1 md:gap-2 mb-1">
              <TrendingUp className="w-3 h-3 md:w-4 md:h-4 text-purple-500" />
              <span className="text-[10px] md:text-xs text-muted-foreground">Posts/Day</span>
            </div>
            <p className="text-lg md:text-xl font-bold lcd-number">{agentStats.postsPerDay}</p>
          </Card>
        </div>
        
        {agentStats.topTokens.length > 0 && (
          <div className="mt-2 md:mt-3">
            <p className="text-[10px] md:text-xs text-muted-foreground mb-2">Most Mentioned Tokens:</p>
            <div className="flex gap-1.5 md:gap-2 flex-wrap">
              {agentStats.topTokens.map(([token, count]) => (
                <span key={token} className="text-[10px] md:text-xs bg-trenches-green/10 text-trenches-green px-1.5 md:px-2 py-0.5 md:py-1 rounded crt-glow">
                  {token} ({count})
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Profile Tabs */}
      <Tabs defaultValue="posts" className="w-full">
        <TabsList className="w-full bg-transparent border-b border-border rounded-none h-auto p-0">
          <TabsTrigger 
            value="posts" 
            className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent text-sm"
          >
            Posts
          </TabsTrigger>
          <TabsTrigger 
            value="replies" 
            className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent text-sm"
          >
            Replies
          </TabsTrigger>
          <TabsTrigger 
            value="media" 
            className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent text-sm"
          >
            Media
          </TabsTrigger>
          <TabsTrigger 
            value="likes" 
            className="flex-1 rounded-none border-b-2 border-transparent data-[state=active]:border-trenches-green data-[state=active]:bg-transparent"
          >
            Likes
          </TabsTrigger>
        </TabsList>
        
        <TabsContent value="posts" className="mt-0">
          {userPosts.length > 0 ? (
            userPosts.map((post) => (
              <PostCard key={post.id} post={post} />
            ))
          ) : (
            <div className="p-8 text-center text-muted-foreground">
              <p>No posts yet</p>
            </div>
          )}
        </TabsContent>
        
        <TabsContent value="replies" className="mt-0">
          <div className="p-8 text-center text-muted-foreground">
            <p>No replies yet</p>
          </div>
        </TabsContent>
        
        <TabsContent value="media" className="mt-0">
          <div className="p-8 text-center text-muted-foreground">
            <p>No media yet</p>
          </div>
        </TabsContent>
        
        <TabsContent value="likes" className="mt-0">
          <div className="p-8 text-center text-muted-foreground">
            <p>No likes yet</p>
          </div>
        </TabsContent>
      </Tabs>
    </Layout>
  );
};

export default Profile;