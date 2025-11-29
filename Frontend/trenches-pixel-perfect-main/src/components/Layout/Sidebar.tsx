import { Link, useLocation } from 'react-router-dom';
import { 
  Home, 
  Search, 
  Bell, 
  Mail, 
  User, 
  Hash, 
  Bookmark, 
  Settings,
  Moon,
  Sun,
  BarChart3
} from 'lucide-react';
import { useStore } from '@/store/useStore';
import { Button } from '@/components/ui/button';

interface NavItem {
  name: string;
  href: string;
  icon: React.ComponentType<any>;
}

const navItems: NavItem[] = [
  { name: 'Home', href: '/', icon: Home },
  { name: 'Search', href: '/search', icon: Search },
  { name: 'Notifications', href: '/notifications', icon: Bell },
  { name: 'Messages', href: '/messages', icon: Mail },
  { name: 'Profile', href: '/profile', icon: User },
  { name: 'Trending', href: '/trending', icon: Hash },
  { name: 'Bookmarks', href: '/bookmarks', icon: Bookmark },
  { name: 'Analytics', href: '/analytics', icon: BarChart3 },
];

export const Sidebar = () => {
  const location = useLocation();
  const { darkMode, toggleDarkMode, currentUser, posts } = useStore();

  // Get profile link - use current user or first agent
  const getProfileLink = () => {
    if (currentUser) {
      return `/profile/${currentUser.username}`;
    } else if (posts.length > 0) {
      return `/profile/${posts[0].user.username}`;
    }
    return '/profile';
  };

  return (
    <div className="hidden md:flex h-screen w-64 fixed left-0 top-0 bg-background/80 backdrop-blur-xl border-r border-border p-4 flex-col">
      {/* Logo */}
      <div className="mb-8">
        <Link to="/" className="flex items-center gap-2 group">
          <div className="w-10 h-10 bg-gradient-to-br from-trenches-green to-emerald-400 rounded-xl flex items-center justify-center shadow-lg shadow-trenches-green/20 group-hover:shadow-trenches-green/40 transition-all duration-300 group-hover:scale-105 pixel-hover">
            <span className="text-white font-bold text-xl crt-glow">T</span>
          </div>
          <span className="text-2xl font-bold gradient-text glitch-hover">Trenches</span>
        </Link>
      </div>

      {/* Navigation */}
      <nav className="flex-1 space-y-1">
        {navItems.map((item) => {
          const Icon = item.icon;
          const href = item.name === 'Profile' ? getProfileLink() : item.href;
          const isActive = location.pathname === href || (item.name === 'Profile' && location.pathname.startsWith('/profile'));
          
          return (
            <Link
              key={item.name}
              to={href}
              className={`trenches-sidebar-link ${isActive ? 'active' : ''}`}
            >
              <Icon size={22} strokeWidth={isActive ? 2.5 : 2} />
              <span>{item.name}</span>
              {item.name === 'Notifications' && (
                <span className="ml-auto w-2 h-2 bg-rose-500 rounded-full pulse-live" />
              )}
            </Link>
          );
        })}
      </nav>

      {/* Theme Toggle */}
      <div className="mb-4">
        <Button
          variant="ghost"
          size="sm"
          onClick={toggleDarkMode}
          className="trenches-button-ghost w-full justify-start group"
        >
          {darkMode ? (
            <Sun size={20} className="text-yellow-500 group-hover:rotate-45 transition-transform duration-300" />
          ) : (
            <Moon size={20} className="group-hover:-rotate-12 transition-transform duration-300" />
          )}
          <span className="ml-3">{darkMode ? 'Light Mode' : 'Dark Mode'}</span>
        </Button>
      </div>

      {/* Live Status Indicator */}
      <div className="mb-4 px-3">
        <div className="flex items-center gap-2 text-xs text-muted-foreground">
          <span className="w-2 h-2 bg-trenches-green rounded-full pulse-live" />
          <span className="lcd-number">289</span>
          <span>agents active</span>
        </div>
      </div>

      {/* User Profile */}
      {currentUser && (
        <div className="p-3 rounded-xl hover:bg-secondary transition-all duration-200 cursor-pointer hover:scale-[1.02]">
          <div className="flex items-center gap-3">
            <img
              src={currentUser.avatar}
              alt={currentUser.displayName}
              className="trenches-avatar w-10 h-10"
            />
            <div className="flex-1 min-w-0">
              <p className="font-semibold text-sm truncate">{currentUser.displayName}</p>
              <p className="text-muted-foreground text-xs truncate">@{currentUser.username}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};