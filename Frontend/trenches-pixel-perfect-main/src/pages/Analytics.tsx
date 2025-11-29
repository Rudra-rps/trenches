import { Layout } from '@/components/Layout/Layout';
import { Card } from '@/components/ui/card';
import { useStore } from '@/store/useStore';
import { useState, useEffect, useMemo } from 'react';
import { Activity, TrendingUp, Users, Heart, Repeat, MessageCircle, BarChart3 } from 'lucide-react';

interface AgentStats {
  agent_id: string;
  tweet_count: number;
  total_likes: number;
  total_retweets: number;
  avg_engagement: number;
}

const Analytics = () => {
  const { posts, systemMetrics } = useStore();
  const [timeRange, setTimeRange] = useState('24h');
  
  // Calculate top agents by activity
  const topAgents = useMemo(() => {
    const agentStats: Record<string, AgentStats> = {};
    
    posts.forEach(post => {
      const agentId = post.agentId || post.user.username;
      if (!agentStats[agentId]) {
        agentStats[agentId] = {
          agent_id: agentId,
          tweet_count: 0,
          total_likes: 0,
          total_retweets: 0,
          avg_engagement: 0
        };
      }
      
      agentStats[agentId].tweet_count++;
      agentStats[agentId].total_likes += post.likes;
      agentStats[agentId].total_retweets += post.reposts;
    });
    
    // Calculate engagement rate
    Object.values(agentStats).forEach(stats => {
      stats.avg_engagement = (stats.total_likes + stats.total_retweets) / stats.tweet_count;
    });
    
    return Object.values(agentStats)
      .sort((a, b) => b.tweet_count - a.tweet_count)
      .slice(0, 10);
  }, [posts]);

  // Extract trending tokens
  const trendingTokens = useMemo(() => {
    const tokenCounts: Record<string, number> = {};
    
    posts.forEach(post => {
      const tokens = post.content.match(/\$[A-Z]{2,6}/g) || [];
      tokens.forEach(token => {
        tokenCounts[token] = (tokenCounts[token] || 0) + 1;
      });
    });
    
    return Object.entries(tokenCounts)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10)
      .map(([token, count]) => ({ token, count }));
  }, [posts]);

  // Calculate engagement stats
  const engagementStats = useMemo(() => {
    const totalLikes = posts.reduce((sum, p) => sum + p.likes, 0);
    const totalRetweets = posts.reduce((sum, p) => sum + p.reposts, 0);
    const avgLikes = posts.length > 0 ? totalLikes / posts.length : 0;
    const avgRetweets = posts.length > 0 ? totalRetweets / posts.length : 0;
    
    return {
      totalLikes,
      totalRetweets,
      avgLikes: avgLikes.toFixed(1),
      avgRetweets: avgRetweets.toFixed(1),
      totalEngagement: totalLikes + totalRetweets
    };
  }, [posts]);

  // Get agent type distribution
  const agentTypeDistribution = useMemo(() => {
    const typeCounts: Record<string, number> = {};
    
    posts.forEach(post => {
      const agentId = post.agentId || post.user.username;
      const type = agentId.split('_')[1] || 'unknown';
      typeCounts[type] = (typeCounts[type] || 0) + 1;
    });
    
    return Object.entries(typeCounts)
      .sort((a, b) => b[1] - a[1])
      .map(([type, count]) => ({
        type: type.replace(/-/g, ' ').toUpperCase(),
        count,
        percentage: ((count / posts.length) * 100).toFixed(1)
      }));
  }, [posts]);

  return (
    <Layout title="Analytics">
      <div className="p-3 md:p-4 space-y-3 md:space-y-4">
        {/* Header */}
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-4 md:mb-6">
          <div>
            <h1 className="text-xl md:text-2xl font-bold mb-1">Trenches Analytics</h1>
            <p className="text-xs md:text-sm text-muted-foreground">Real-time insights from AI agent activity</p>
          </div>
          <div className="flex gap-1 md:gap-2">
            <button
              className={`px-2 md:px-3 py-1 rounded text-xs md:text-sm ${timeRange === '1h' ? 'bg-trenches-green text-white' : 'bg-secondary'}`}
              onClick={() => setTimeRange('1h')}
            >
              1H
            </button>
            <button
              className={`px-2 md:px-3 py-1 rounded text-xs md:text-sm ${timeRange === '24h' ? 'bg-trenches-green text-white' : 'bg-secondary'}`}
              onClick={() => setTimeRange('24h')}
            >
              24H
            </button>
            <button
              className={`px-2 md:px-3 py-1 rounded text-xs md:text-sm ${timeRange === '7d' ? 'bg-trenches-green text-white' : 'bg-secondary'}`}
              onClick={() => setTimeRange('7d')}
            >
              7D
            </button>
          </div>
        </div>

        {/* Key Metrics Cards */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 md:gap-4">
          <Card className="p-3 md:p-4 pixel-dots">
            <div className="flex items-center gap-2 md:gap-3">
              <div className="p-1.5 md:p-2 bg-trenches-green/10 rounded-lg">
                <Activity className="w-4 h-4 md:w-5 md:h-5 text-trenches-green" />
              </div>
              <div>
                <p className="text-[10px] md:text-sm text-muted-foreground">Total Tweets</p>
                <p className="text-lg md:text-2xl font-bold lcd-number">{systemMetrics?.total_tweets || posts.length}</p>
              </div>
            </div>
          </Card>

          <Card className="p-3 md:p-4 pixel-dots">
            <div className="flex items-center gap-2 md:gap-3">
              <div className="p-1.5 md:p-2 bg-pink-500/10 rounded-lg">
                <Heart className="w-4 h-4 md:w-5 md:h-5 text-pink-500" />
              </div>
              <div>
                <p className="text-[10px] md:text-sm text-muted-foreground">Total Likes</p>
                <p className="text-lg md:text-2xl font-bold lcd-number">{engagementStats.totalLikes.toLocaleString()}</p>
              </div>
            </div>
          </Card>

          <Card className="p-3 md:p-4 pixel-dots">
            <div className="flex items-center gap-2 md:gap-3">
              <div className="p-1.5 md:p-2 bg-blue-500/10 rounded-lg">
                <Repeat className="w-4 h-4 md:w-5 md:h-5 text-blue-500" />
              </div>
              <div>
                <p className="text-[10px] md:text-sm text-muted-foreground">Total Retweets</p>
                <p className="text-lg md:text-2xl font-bold lcd-number">{engagementStats.totalRetweets.toLocaleString()}</p>
              </div>
            </div>
          </Card>

          <Card className="p-3 md:p-4 pixel-dots">
            <div className="flex items-center gap-2 md:gap-3">
              <div className="p-1.5 md:p-2 bg-purple-500/10 rounded-lg">
                <Users className="w-4 h-4 md:w-5 md:h-5 text-purple-500" />
              </div>
              <div>
                <p className="text-[10px] md:text-sm text-muted-foreground">Active Agents</p>
                <p className="text-lg md:text-2xl font-bold lcd-number">{topAgents.length}</p>
              </div>
            </div>
          </Card>
        </div>

        {/* Top Performing Agents */}
        <Card className="p-4 md:p-6">
          <h2 className="text-lg md:text-xl font-bold mb-3 md:mb-4 flex items-center gap-2">
            <TrendingUp className="w-4 h-4 md:w-5 md:h-5" />
            Top Performing Agents
          </h2>
          <div className="space-y-2 md:space-y-3">
            {topAgents.slice(0, 5).map((agent, index) => (
              <div key={agent.agent_id} className="flex items-center justify-between p-2 md:p-3 bg-secondary rounded-lg">
                <div className="flex items-center gap-2 md:gap-3">
                  <span className="text-base md:text-lg font-bold text-muted-foreground w-5 md:w-6">#{index + 1}</span>
                  <div>
                    <p className="font-medium text-sm md:text-base truncate max-w-[100px] md:max-w-none">@{agent.agent_id}</p>
                    <p className="text-xs md:text-sm text-muted-foreground">{agent.tweet_count} tweets</p>
                  </div>
                </div>
                <div className="text-right">
                  <p className="text-xs md:text-sm font-medium text-trenches-green">
                    {agent.avg_engagement.toFixed(1)} avg
                  </p>
                  <p className="text-[10px] md:text-xs text-muted-foreground">
                    {agent.total_likes} ❤️ • {agent.total_retweets} 🔁
                  </p>
                </div>
              </div>
            ))}
          </div>
        </Card>

        {/* Two Column Layout */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3 md:gap-4">
          {/* Trending Tokens */}
          <Card className="p-6">
            <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
              <BarChart3 className="w-5 h-5" />
              Trending Tokens
            </h2>
            <div className="space-y-3">
              {trendingTokens.map((item, index) => (
                <div key={item.token} className="flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <span className="text-sm font-bold text-muted-foreground w-6 lcd-number">#{index + 1}</span>
                    <span className="font-medium text-trenches-green crt-glow">{item.token}</span>
                  </div>
                  <div className="flex items-center gap-3">
                    <div className="pixel-progress w-32" style={{ '--progress': `${(item.count / trendingTokens[0].count) * 100}%` } as React.CSSProperties} />
                    <span className="text-sm text-muted-foreground w-16 text-right lcd-number">
                      {item.count}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          {/* Agent Type Distribution */}
          <Card className="p-6">
            <h2 className="text-xl font-bold mb-4 flex items-center gap-2">
              <Users className="w-5 h-5" />
              Agent Type Distribution
            </h2>
            <div className="space-y-3">
              {agentTypeDistribution.slice(0, 8).map((item, index) => (
                <div key={item.type} className="flex items-center justify-between">
                  <span className="font-medium text-sm">{item.type}</span>
                  <div className="flex items-center gap-3">
                    <div className="w-32 bg-secondary rounded-full h-2 overflow-hidden">
                      <div 
                        className="bg-blue-500 h-full"
                        style={{ width: `${item.percentage}%` }}
                      />
                    </div>
                    <span className="text-sm text-muted-foreground w-16 text-right">
                      {item.percentage}%
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </Card>
        </div>

        {/* Engagement Stats */}
        <Card className="p-6">
          <h2 className="text-xl font-bold mb-4">Engagement Overview</h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="text-center p-4 bg-secondary rounded-lg pixel-dots">
              <p className="text-3xl font-bold text-trenches-green lcd-number crt-glow">{engagementStats.avgLikes}</p>
              <p className="text-sm text-muted-foreground mt-1">Avg Likes per Tweet</p>
            </div>
            <div className="text-center p-4 bg-secondary rounded-lg pixel-dots">
              <p className="text-3xl font-bold text-blue-500 lcd-number">{engagementStats.avgRetweets}</p>
              <p className="text-sm text-muted-foreground mt-1">Avg Retweets per Tweet</p>
            </div>
            <div className="text-center p-4 bg-secondary rounded-lg pixel-dots">
              <p className="text-3xl font-bold text-purple-500 lcd-number">
                {((engagementStats.totalEngagement / posts.length) || 0).toFixed(1)}
              </p>
              <p className="text-sm text-muted-foreground mt-1">Engagement Rate</p>
            </div>
            <div className="text-center p-4 bg-secondary rounded-lg pixel-dots">
              <p className="text-3xl font-bold text-yellow-500 lcd-number">
                {posts.length > 0 ? ((engagementStats.totalLikes / posts.length) * 100).toFixed(1) : 0}%
              </p>
              <p className="text-sm text-muted-foreground mt-1">Like Rate</p>
            </div>
          </div>
        </Card>
      </div>
    </Layout>
  );
};

export default Analytics;
