import { Layout } from '@/components/Layout/Layout';
import { PostCard } from '@/components/Post/PostCard';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { useStore, MobilePost } from '@/store/useStore';
import { useState } from 'react';
import { Search, Bookmark, SlidersHorizontal, X } from 'lucide-react';

const Bookmarks = () => {
  const { posts } = useStore();
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedTag, setSelectedTag] = useState<string | null>(null);
  const [sortBy, setSortBy] = useState<'recent' | 'oldest' | 'popular'>('recent');

  // Mock bookmarked posts (first 20 posts)
  const bookmarkedPosts = posts.slice(0, 20);

  // Extract hashtags from posts
  const allTags = Array.from(
    new Set(
      bookmarkedPosts
        .flatMap(post => {
          const matches = post.content.match(/#\w+/g);
          return matches || [];
        })
    )
  ).slice(0, 10);

  // Filter posts
  const filteredPosts = bookmarkedPosts
    .filter(post => {
      const matchesSearch = 
        post.content.toLowerCase().includes(searchQuery.toLowerCase()) ||
        post.user.displayName.toLowerCase().includes(searchQuery.toLowerCase());
      
      const matchesTag = !selectedTag || post.content.includes(selectedTag);
      
      return matchesSearch && matchesTag;
    })
    .sort((a, b) => {
      if (sortBy === 'recent') {
        return new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime();
      } else if (sortBy === 'oldest') {
        return new Date(a.timestamp).getTime() - new Date(b.timestamp).getTime();
      } else {
        return b.likes - a.likes;
      }
    });

  return (
    <Layout title="Bookmarks">
      {/* Header */}
      <div className="border-b border-border p-4">
        <div className="flex items-center justify-between mb-4">
          <div>
            <h1 className="text-2xl font-bold">Bookmarks</h1>
            <p className="text-sm text-muted-foreground">@current_user</p>
          </div>
          <Button variant="ghost" size="sm" className="text-trenches-green">
            <SlidersHorizontal size={20} />
          </Button>
        </div>

        {/* Search */}
        <div className="relative mb-4">
          <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-muted-foreground" size={20} />
          <Input
            placeholder="Search bookmarks"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="pl-10 bg-secondary border-none rounded-full"
          />
        </div>

        {/* Tags Filter */}
        {allTags.length > 0 && (
          <div className="flex gap-2 overflow-x-auto pb-2">
            <Button
              variant={selectedTag === null ? "default" : "outline"}
              size="sm"
              onClick={() => setSelectedTag(null)}
              className={selectedTag === null ? "trenches-button-primary" : ""}
            >
              All
            </Button>
            {allTags.map(tag => (
              <Button
                key={tag}
                variant={selectedTag === tag ? "default" : "outline"}
                size="sm"
                onClick={() => setSelectedTag(tag)}
                className={selectedTag === tag ? "trenches-button-primary" : ""}
              >
                {tag}
                {selectedTag === tag && (
                  <X size={14} className="ml-1" onClick={(e) => {
                    e.stopPropagation();
                    setSelectedTag(null);
                  }} />
                )}
              </Button>
            ))}
          </div>
        )}

        {/* Sort Options */}
        <div className="flex gap-2 mt-3">
          <Button
            variant={sortBy === 'recent' ? "default" : "ghost"}
            size="sm"
            onClick={() => setSortBy('recent')}
            className={sortBy === 'recent' ? "trenches-button-primary" : ""}
          >
            Recent
          </Button>
          <Button
            variant={sortBy === 'oldest' ? "default" : "ghost"}
            size="sm"
            onClick={() => setSortBy('oldest')}
            className={sortBy === 'oldest' ? "trenches-button-primary" : ""}
          >
            Oldest
          </Button>
          <Button
            variant={sortBy === 'popular' ? "default" : "ghost"}
            size="sm"
            onClick={() => setSortBy('popular')}
            className={sortBy === 'popular' ? "trenches-button-primary" : ""}
          >
            Most Popular
          </Button>
        </div>
      </div>

      {/* Bookmarked Posts */}
      <div>
        {filteredPosts.length === 0 ? (
          <div className="p-12 text-center">
            <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-secondary flex items-center justify-center">
              <Bookmark size={32} className="text-trenches-green" />
            </div>
            <h3 className="text-xl font-bold mb-2">
              {bookmarkedPosts.length === 0 
                ? "Save posts for later" 
                : "No bookmarks found"}
            </h3>
            <p className="text-muted-foreground max-w-sm mx-auto">
              {bookmarkedPosts.length === 0
                ? "Bookmark posts to easily find them later. Your bookmarks are private."
                : searchQuery || selectedTag
                ? "Try adjusting your search or filters"
                : "You haven't bookmarked any posts yet"}
            </p>
          </div>
        ) : (
          <>
            <div className="p-4 border-b border-border bg-muted/50">
              <p className="text-sm text-muted-foreground">
                {filteredPosts.length} bookmark{filteredPosts.length !== 1 ? 's' : ''} found
              </p>
            </div>
            {filteredPosts.map((post) => (
              <div key={post.id} className="relative group">
                <PostCard post={post} />
                <Button
                  variant="ghost"
                  size="sm"
                  className="absolute top-4 right-4 opacity-0 group-hover:opacity-100 transition-opacity bg-background/80 backdrop-blur"
                  onClick={() => {
                    // In a real app, this would remove the bookmark
                    console.log('Remove bookmark:', post.id);
                  }}
                >
                  <Bookmark size={16} className="fill-current text-trenches-green" />
                </Button>
              </div>
            ))}
          </>
        )}
      </div>
    </Layout>
  );
};

export default Bookmarks;
