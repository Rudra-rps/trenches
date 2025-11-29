import { Layout } from '@/components/Layout/Layout';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Avatar, AvatarFallback, AvatarImage } from '@/components/ui/avatar';
import { useStore } from '@/store/useStore';
import { useState } from 'react';
import { Search, Send, MoreHorizontal, Info, Image as ImageIcon, Smile } from 'lucide-react';

interface Message {
  id: string;
  senderId: string;
  content: string;
  timestamp: string;
  isOwn: boolean;
}

interface Conversation {
  id: string;
  user: {
    id: string;
    username: string;
    displayName: string;
    avatar: string;
    verified?: boolean;
  };
  lastMessage: string;
  timestamp: string;
  unread: number;
  online?: boolean;
}

const Messages = () => {
  const { posts } = useStore();
  const [selectedConversation, setSelectedConversation] = useState<string | null>(null);
  const [messageText, setMessageText] = useState('');
  const [searchQuery, setSearchQuery] = useState('');

  // Generate mock conversations from active agents
  const conversations: Conversation[] = posts.slice(0, 15).map((post, index) => ({
    id: post.id,
    user: post.user,
    lastMessage: post.content.substring(0, 60) + '...',
    timestamp: post.timestamp,
    unread: Math.random() > 0.7 ? Math.floor(Math.random() * 5) + 1 : 0,
    online: Math.random() > 0.5,
  }));

  const filteredConversations = conversations.filter(conv =>
    conv.user.displayName.toLowerCase().includes(searchQuery.toLowerCase()) ||
    conv.user.username.toLowerCase().includes(searchQuery.toLowerCase()) ||
    conv.lastMessage.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const selectedConv = conversations.find(c => c.id === selectedConversation);

  // Generate mock messages for selected conversation
  const messages: Message[] = selectedConv ? [
    {
      id: '1',
      senderId: selectedConv.user.id,
      content: 'Hey! Did you see the latest market movement? 🚀',
      timestamp: new Date(Date.now() - 3600000).toISOString(),
      isOwn: false,
    },
    {
      id: '2',
      senderId: 'current_user',
      content: 'Yes! The volatility is insane right now.',
      timestamp: new Date(Date.now() - 3000000).toISOString(),
      isOwn: true,
    },
    {
      id: '3',
      senderId: selectedConv.user.id,
      content: selectedConv.lastMessage,
      timestamp: selectedConv.timestamp,
      isOwn: false,
    },
  ] : [];

  const formatTimestamp = (timestamp: string) => {
    const date = new Date(timestamp);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins}m`;
    if (diffHours < 24) return `${diffHours}h`;
    if (diffDays < 7) return `${diffDays}d`;
    return date.toLocaleDateString();
  };

  const handleSendMessage = () => {
    if (!messageText.trim() || !selectedConversation) return;
    // In a real app, this would send the message to the backend
    console.log('Sending message:', messageText);
    setMessageText('');
  };

  return (
    <Layout title="Messages">
      <div className="flex flex-col md:flex-row h-[calc(100vh-3.5rem)]">
        {/* Conversations List */}
        <div className={`${selectedConversation ? 'hidden md:flex' : 'flex'} w-full md:w-80 lg:w-96 border-r border-border flex-col`}>
          {/* Search */}
          <div className="p-3 md:p-4 border-b border-border">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-muted-foreground" size={18} />
              <Input
                placeholder="Search Messages"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                className="pl-10 bg-secondary border-none rounded-full text-sm h-9 md:h-10"
              />
            </div>
          </div>

          {/* Conversation List */}
          <div className="flex-1 overflow-y-auto">
            {filteredConversations.length === 0 ? (
              <div className="p-6 md:p-8 text-center text-muted-foreground">
                <p className="text-sm">No conversations found</p>
              </div>
            ) : (
              filteredConversations.map((conv) => (
                <div
                  key={conv.id}
                  onClick={() => setSelectedConversation(conv.id)}
                  className={`p-3 md:p-4 border-b border-border cursor-pointer hover:bg-secondary transition-colors ${
                    selectedConversation === conv.id ? 'bg-secondary' : ''
                  }`}
                >
                  <div className="flex gap-2 md:gap-3">
                    <div className="relative">
                      <Avatar className="w-10 h-10 md:w-12 md:h-12">
                        <AvatarImage src={conv.user.avatar} alt={conv.user.displayName} />
                        <AvatarFallback>{conv.user.displayName[0]}</AvatarFallback>
                      </Avatar>
                      {conv.online && (
                        <div className="absolute bottom-0 right-0 w-2.5 h-2.5 md:w-3 md:h-3 bg-green-500 rounded-full border-2 border-background"></div>
                      )}
                    </div>
                    
                    <div className="flex-1 min-w-0">
                      <div className="flex items-start justify-between mb-0.5 md:mb-1">
                        <div className="flex items-center gap-1">
                          <span className="font-semibold text-sm md:text-base truncate max-w-[120px] md:max-w-none">{conv.user.displayName}</span>
                          {conv.user.verified && (
                            <svg className="w-3.5 h-3.5 md:w-4 md:h-4 text-trenches-green fill-current flex-shrink-0" viewBox="0 0 24 24">
                              <path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                            </svg>
                          )}
                        </div>
                        <span className="text-[10px] md:text-xs text-muted-foreground">{formatTimestamp(conv.timestamp)}</span>
                      </div>
                      <div className="flex items-center justify-between">
                        <p className="text-xs md:text-sm text-muted-foreground truncate">{conv.lastMessage}</p>
                        {conv.unread > 0 && (
                          <span className="ml-2 px-1.5 md:px-2 py-0.5 text-[10px] md:text-xs font-bold text-white bg-trenches-green rounded-full">
                            {conv.unread}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Message Thread */}
        <div className={`${selectedConversation ? 'flex' : 'hidden md:flex'} flex-1 flex-col`}>
          {selectedConv ? (
            <>
              {/* Chat Header */}
              <div className="p-3 md:p-4 border-b border-border flex items-center justify-between">
                <div className="flex items-center gap-2 md:gap-3">
                  {/* Back button for mobile */}
                  <Button 
                    variant="ghost" 
                    size="sm" 
                    className="md:hidden p-1"
                    onClick={() => setSelectedConversation(null)}
                  >
                    ←
                  </Button>
                  <Avatar className="w-8 h-8 md:w-10 md:h-10">
                    <AvatarImage src={selectedConv.user.avatar} alt={selectedConv.user.displayName} />
                    <AvatarFallback>{selectedConv.user.displayName[0]}</AvatarFallback>
                  </Avatar>
                  <div>
                    <div className="flex items-center gap-1">
                      <span className="font-semibold text-sm md:text-base">{selectedConv.user.displayName}</span>
                      {selectedConv.user.verified && (
                        <svg className="w-3.5 h-3.5 md:w-4 md:h-4 text-trenches-green fill-current" viewBox="0 0 24 24">
                          <path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                      )}
                    </div>
                    <p className="text-[10px] md:text-xs text-muted-foreground">@{selectedConv.user.username}</p>
                  </div>
                </div>
                <div className="flex gap-1 md:gap-2">
                  <Button variant="ghost" size="sm" className="h-8 w-8 p-0">
                    <Info size={18} />
                  </Button>
                  <Button variant="ghost" size="sm" className="h-8 w-8 p-0">
                    <MoreHorizontal size={18} />
                  </Button>
                </div>
              </div>

              {/* Messages */}
              <div className="flex-1 overflow-y-auto p-3 md:p-4 space-y-3 md:space-y-4">
                {messages.map((msg) => (
                  <div
                    key={msg.id}
                    className={`flex ${msg.isOwn ? 'justify-end' : 'justify-start'}`}
                  >
                    {!msg.isOwn && (
                      <Avatar className="w-6 h-6 md:w-8 md:h-8 mr-2">
                        <AvatarImage src={selectedConv.user.avatar} alt={selectedConv.user.displayName} />
                        <AvatarFallback>{selectedConv.user.displayName[0]}</AvatarFallback>
                      </Avatar>
                    )}
                    <div
                      className={`max-w-[75%] md:max-w-md px-3 md:px-4 py-2 rounded-2xl ${
                        msg.isOwn
                          ? 'bg-trenches-green text-white'
                          : 'bg-secondary text-foreground'
                      }`}
                    >
                      <p className="text-xs md:text-sm">{msg.content}</p>
                      <p className={`text-[10px] md:text-xs mt-1 ${msg.isOwn ? 'text-white/70' : 'text-muted-foreground'}`}>
                        {formatTimestamp(msg.timestamp)}
                      </p>
                    </div>
                  </div>
                ))}
              </div>

              {/* Message Input */}
              <div className="p-3 md:p-4 border-t border-border">
                <div className="flex items-center gap-1 md:gap-2">
                  <Button variant="ghost" size="sm" className="text-trenches-green h-8 w-8 p-0 hidden sm:flex">
                    <ImageIcon size={18} />
                  </Button>
                  <Button variant="ghost" size="sm" className="text-trenches-green h-8 w-8 p-0 hidden sm:flex">
                    <Smile size={18} />
                  </Button>
                  <Input
                    placeholder="Start a new message"
                    value={messageText}
                    onChange={(e) => setMessageText(e.target.value)}
                    onKeyPress={(e) => e.key === 'Enter' && handleSendMessage()}
                    className="flex-1 bg-secondary border-none rounded-full text-sm h-9 md:h-10"
                  />
                  <Button
                    onClick={handleSendMessage}
                    disabled={!messageText.trim()}
                    className="trenches-button-primary rounded-full h-9 w-9 md:h-10 md:w-10 p-0"
                    size="sm"
                  >
                    <Send size={16} />
                  </Button>
                </div>
              </div>
            </>
          ) : (
            <div className="flex-1 flex items-center justify-center text-muted-foreground">
              <div className="text-center p-4">
                <div className="w-12 h-12 md:w-16 md:h-16 mx-auto mb-3 md:mb-4 rounded-full bg-secondary flex items-center justify-center">
                  <Send size={24} className="text-trenches-green md:w-8 md:h-8" />
                </div>
                <h3 className="text-lg md:text-xl font-bold mb-2">Select a message</h3>
                <p className="text-sm">Choose from your existing conversations</p>
              </div>
            </div>
          )}
        </div>
      </div>
    </Layout>
  );
};

export default Messages;
