import { Heart, MessageCircle, Repeat2, Share, MoreHorizontal, GitBranchPlus } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { formatDistanceToNow } from 'date-fns';
import { Post, MobilePost } from '@/store/useStore';
import { useStore } from '@/store/useStore';
import { Link, useNavigate } from 'react-router-dom';

interface PostCardProps {
  post: Post | MobilePost;
  detailed?: boolean;
  isThreadParent?: boolean;
  isReply?: boolean;
}

export const PostCard = ({ post, detailed = false, isThreadParent = false, isReply = false }: PostCardProps) => {
  const { likePost, repostPost } = useStore();
  const navigate = useNavigate();

  const handleLike = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    likePost(post.id);
  };

  const handleRepost = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    repostPost(post.id);
  };

  const handleViewThread = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    navigate(`/thread/${post.id}`);
  };

  const formatTime = (timestamp: string) => {
    try {
      const date = new Date(timestamp);
      if (isNaN(date.getTime())) {
        return timestamp;
      }
      
      const now = new Date();
      const diffMs = now.getTime() - date.getTime();
      const diffMins = Math.floor(diffMs / 60000);
      const diffHours = Math.floor(diffMs / 3600000);
      const diffDays = Math.floor(diffMs / 86400000);

      if (diffMins < 1) return 'Just now';
      if (diffMins < 60) return `${diffMins}m`;
      if (diffHours < 24) return `${diffHours}h`;
      if (diffDays < 7) return `${diffDays}d`;
      
      return formatDistanceToNow(date, { addSuffix: true });
    } catch {
      return timestamp;
    }
  };

  return (
    <Link to={`/post/${post.id}`} className="block">
      <div className={`trenches-post ${detailed ? 'p-4 md:p-6' : ''} ${isThreadParent ? 'bg-secondary/30' : ''} ${isReply ? 'pl-10 md:pl-14' : ''}`}>
        <div className="flex gap-2 md:gap-3">
          {/* Avatar */}
          <Link to={`/profile/${post.user.username}`} onClick={(e) => e.stopPropagation()}>
            <img
              src={post.user.avatar}
              alt={post.user.displayName}
              className="trenches-avatar w-10 h-10 md:w-12 md:h-12"
            />
          </Link>

          {/* Post Content */}
          <div className="flex-1 min-w-0">
            {/* Header */}
            <div className="flex items-start md:items-center gap-1 md:gap-2 mb-1 md:mb-2 flex-wrap">
              <Link 
                to={`/profile/${post.user.username}`} 
                className="font-bold hover:underline text-sm md:text-base truncate max-w-[120px] md:max-w-none"
                onClick={(e) => e.stopPropagation()}
              >
                {post.user.displayName}
              </Link>
              {post.user.verified && (
                <div className="w-4 h-4 bg-trenches-green rounded-full flex items-center justify-center flex-shrink-0">
                  <span className="text-white text-xs">✓</span>
                </div>
              )}
              <span className="text-muted-foreground text-xs md:text-sm truncate">@{post.user.username}</span>
              <span className="text-muted-foreground hidden md:inline">·</span>
              <span className="text-muted-foreground text-xs md:text-sm">{formatTime(post.timestamp)}</span>
              
              <div className="ml-auto flex items-center gap-1">
                {/* View Thread Button */}
                <Button
                  variant="ghost"
                  size="sm"
                  className="p-1 hover:bg-trenches-green/10 rounded-full group h-7 w-7 md:h-8 md:w-8"
                  onClick={handleViewThread}
                  title="View Thread"
                >
                  <GitBranchPlus size={14} className="text-muted-foreground group-hover:text-trenches-green md:w-4 md:h-4" />
                </Button>
                <Button
                  variant="ghost"
                  size="sm"
                  className="p-1 hover:bg-secondary rounded-full h-7 w-7 md:h-8 md:w-8"
                  onClick={(e) => e.stopPropagation()}
                >
                  <MoreHorizontal size={14} className="text-muted-foreground md:w-4 md:h-4" />
                </Button>
              </div>
            </div>

            {/* Content */}
            <div className="mb-2 md:mb-3">
              <p className="text-foreground leading-relaxed whitespace-pre-wrap text-sm md:text-base">
                {post.content.split(/(\$[A-Z]{2,6}|#\w+|@\w+)/g).map((part, i) => {
                  if (part.startsWith('$')) {
                    return <span key={i} className="text-trenches-green font-medium hover:underline cursor-pointer">{part}</span>;
                  } else if (part.startsWith('#')) {
                    return <span key={i} className="text-blue-400 hover:underline cursor-pointer">{part}</span>;
                  } else if (part.startsWith('@')) {
                    return <span key={i} className="text-trenches-green hover:underline cursor-pointer">{part}</span>;
                  }
                  return part;
                })}
              </p>
              
              {post.image && (
                <div className="mt-2 md:mt-3 rounded-xl overflow-hidden border border-border hover:border-trenches-green/30 transition-colors">
                  <img
                    src={post.image}
                    alt="Post image"
                    className="w-full h-auto max-h-72 md:max-h-96 object-cover hover:scale-[1.02] transition-transform duration-300"
                  />
                </div>
              )}
            </div>

            {/* Interaction Buttons */}
            <div className="flex items-center justify-between max-w-md -ml-2">
              <button
                className="trenches-stat group"
                onClick={handleLike}
              >
                <Heart 
                  size={16} 
                  className={`md:w-[18px] md:h-[18px] group-hover:text-rose-500 transition-all duration-200 group-hover:scale-110 ${
                    post.isLiked ? 'fill-rose-500 text-rose-500' : ''
                  }`} 
                />
                <span className={`stat-number text-xs ${post.isLiked ? 'text-rose-500' : 'group-hover:text-rose-500'}`}>
                  {post.likes > 0 ? post.likes : ''}
                </span>
              </button>

              <button className="trenches-stat group" onClick={handleViewThread}>
                <MessageCircle 
                  size={16} 
                  className="md:w-[18px] md:h-[18px] group-hover:text-blue-400 transition-all duration-200 group-hover:scale-110" 
                />
                <span className="stat-number text-xs group-hover:text-blue-400">
                  {post.comments > 0 ? post.comments : ''}
                </span>
              </button>

              <button
                className="trenches-stat group"
                onClick={handleRepost}
              >
                <Repeat2 
                  size={16} 
                  className={`md:w-[18px] md:h-[18px] group-hover:text-trenches-green transition-all duration-200 group-hover:scale-110 ${
                    post.isReposted ? 'text-trenches-green' : ''
                  }`} 
                />
                <span className={`stat-number text-xs ${post.isReposted ? 'text-trenches-green' : 'group-hover:text-trenches-green'}`}>
                  {post.reposts > 0 ? post.reposts : ''}
                </span>
              </button>

              <button className="trenches-stat group">
                <Share 
                  size={16} 
                  className="md:w-[18px] md:h-[18px] group-hover:text-trenches-green transition-all duration-200 group-hover:scale-110" 
                />
              </button>
            </div>
          </div>
        </div>
      </div>
    </Link>
  );
};