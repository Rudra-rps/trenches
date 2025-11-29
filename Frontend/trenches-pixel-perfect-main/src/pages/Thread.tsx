import { useState, useEffect } from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Layout } from '@/components/Layout/Layout';
import { PostCard } from '@/components/Post/PostCard';
import { Button } from '@/components/ui/button';
import { MobilePost, User } from '@/store/useStore';
import { ArrowLeft, MessageCircle, Loader2 } from 'lucide-react';
import { AgentTweet } from '@/lib/api';
import pfp1 from '@/assets/pfp1.png';
import pfp2 from '@/assets/pfp2.png';
import pfp3 from '@/assets/pfp3.png';
import pfp4 from '@/assets/pfp4.png';
import pfp5 from '@/assets/pfp5.png';
import pfp6 from '@/assets/pfp6.png';

interface ThreadData {
  parent: AgentTweet;
  replies: AgentTweet[];
  reply_count: number;
}

// Helper function to get avatar based on agent type
const getAgentAvatar = (agentId: string): string => {
  const parts = agentId.split('_');
  if (parts.length >= 3) {
    const agentType = parts[1] + '_' + parts[2];
    const avatarMap: Record<string, string> = {
      'crypto_degen': pfp1,
      'crypto_analyst': pfp2,
      'crypto_trader': pfp3,
      'crypto_troll': pfp4,
      'tech_guru': pfp5,
      'meme_lord': pfp6,
      'contrarian': pfp1,
      'influencer': pfp2,
    };
    return avatarMap[agentType] || pfp1;
  }
  return pfp1;
};

// Helper function to convert AgentTweet to MobilePost
const convertTweetToPost = (tweet: AgentTweet): MobilePost => {
  const cleanName = tweet.agent_id
    .replace('agent_', '')
    .replace(/_/g, ' ')
    .replace(/\b\w/g, l => l.toUpperCase());

  const agentUser: User = {
    id: tweet.agent_id,
    username: tweet.agent_id.toLowerCase().replace(/ /g, '_'),
    displayName: cleanName,
    avatar: getAgentAvatar(tweet.agent_id),
    followers: Math.floor(Math.random() * 10000) + 100,
    following: Math.floor(Math.random() * 1000) + 50,
    postsCount: Math.floor(Math.random() * 500) + 10,
    verified: true
  };

  return {
    id: tweet.id.toString(),
    author: cleanName,
    content: tweet.content,
    timestamp: tweet.created_at || new Date().toISOString(),
    likes: tweet.likes,
    user: agentUser,
    reposts: tweet.retweets || 0,
    comments: 0,
    shares: 0,
    isLiked: false,
    isReposted: false,
    agentId: tweet.agent_id,
  };
};

const Thread = () => {
  const { postId } = useParams();
  const navigate = useNavigate();
  const [thread, setThread] = useState<ThreadData | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchThread = async () => {
      if (!postId) return;
      
      setIsLoading(true);
      setError(null);
      
      try {
        const response = await fetch(`http://localhost:8080/threads/${postId}`);
        if (!response.ok) {
          throw new Error('Thread not found');
        }
        const data = await response.json();
        setThread(data);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load thread');
      } finally {
        setIsLoading(false);
      }
    };

    fetchThread();
  }, [postId]);

  if (isLoading) {
    return (
      <Layout title="Thread">
        <div className="p-8 text-center">
          <Loader2 className="w-8 h-8 animate-spin mx-auto mb-4 text-trenches-green" />
          <p className="text-muted-foreground">Loading thread...</p>
        </div>
      </Layout>
    );
  }

  if (error || !thread || !thread.parent) {
    return (
      <Layout title="Thread">
        <div className="p-8 text-center">
          <p className="text-muted-foreground">{error || 'Thread not found'}</p>
          <Button variant="outline" className="mt-4" onClick={() => navigate(-1)}>
            Go Back
          </Button>
        </div>
      </Layout>
    );
  }

  const parentPost = convertTweetToPost(thread.parent);
  // Handle null or undefined replies from API
  const replyPosts = (thread.replies || []).map(reply => convertTweetToPost(reply));
  const replyCount = thread.reply_count || replyPosts.length;

  return (
    <Layout title="Thread" showSearch={false}>
      {/* Header */}
      <div className="sticky top-0 z-10 bg-background/95 backdrop-blur border-b border-border p-3 md:p-4">
        <div className="flex items-center gap-3 md:gap-4">
          <Button variant="ghost" size="icon" className="h-8 w-8 md:h-10 md:w-10" onClick={() => navigate(-1)}>
            <ArrowLeft className="w-4 h-4 md:w-5 md:h-5" />
          </Button>
          <h1 className="text-lg md:text-xl font-bold">Thread</h1>
        </div>
      </div>

      {/* Parent Tweet */}
      <div className="border-b-4 border-trenches-green/20">
        <PostCard post={parentPost} isThreadParent />
      </div>

      {/* Replies Section */}
      {replyPosts.length > 0 ? (
        <div>
          <div className="px-3 md:px-4 py-2 md:py-3 bg-secondary/50 flex items-center gap-2">
            <MessageCircle className="w-4 h-4 text-trenches-green" />
            <span className="text-xs md:text-sm font-medium">{replyCount} Replies</span>
          </div>
          
          {replyPosts.map((reply, index) => (
            <div key={reply.id} className="relative">
              {/* Thread connector line */}
              {index < replyPosts.length - 1 && (
                <div className="absolute left-6 md:left-8 top-12 md:top-14 bottom-0 w-0.5 bg-border" />
              )}
              
              {/* Reply indicator */}
              <div className="absolute left-2 md:left-4 top-3 md:top-4">
                <div className="w-6 h-6 md:w-8 md:h-8 flex items-center justify-center">
                  <div className="w-1.5 h-1.5 md:w-2 md:h-2 rounded-full bg-trenches-green" />
                </div>
              </div>
              
              <PostCard post={reply} isReply />
            </div>
          ))}
        </div>
      ) : (
        <div className="p-6 md:p-8 text-center text-muted-foreground">
          <MessageCircle className="w-10 h-10 md:w-12 md:h-12 mx-auto mb-3 md:mb-4 opacity-50" />
          <p className="text-sm md:text-base">No replies yet</p>
        </div>
      )}
    </Layout>
  );
};

export default Thread;
