import { Link, useLocation } from 'react-router-dom';
import { Home, Search, Bell, User, BarChart3 } from 'lucide-react';
import { useStore } from '@/store/useStore';

const navItems = [
  { name: 'Home', href: '/', icon: Home },
  { name: 'Search', href: '/search', icon: Search },
  { name: 'Notifications', href: '/notifications', icon: Bell },
  { name: 'Analytics', href: '/analytics', icon: BarChart3 },
  { name: 'Profile', href: '/profile', icon: User },
];

export const MobileNav = () => {
  const location = useLocation();
  const { currentUser, posts } = useStore();

  const getProfileLink = () => {
    if (currentUser) {
      return `/profile/${currentUser.username}`;
    } else if (posts.length > 0) {
      return `/profile/${posts[0].user.username}`;
    }
    return '/profile';
  };

  return (
    <nav className="md:hidden fixed bottom-0 left-0 right-0 z-50 bg-background/95 backdrop-blur-xl border-t border-border safe-area-bottom">
      <div className="flex items-center justify-around h-16">
        {navItems.map((item) => {
          const Icon = item.icon;
          const href = item.name === 'Profile' ? getProfileLink() : item.href;
          const isActive = location.pathname === href || 
            (item.name === 'Profile' && location.pathname.startsWith('/profile')) ||
            (item.name === 'Home' && location.pathname === '/');

          return (
            <Link
              key={item.name}
              to={href}
              className={`flex flex-col items-center justify-center flex-1 h-full transition-colors ${
                isActive 
                  ? 'text-trenches-green' 
                  : 'text-muted-foreground hover:text-foreground'
              }`}
            >
              <Icon size={24} strokeWidth={isActive ? 2.5 : 2} />
              <span className="text-[10px] mt-1">{item.name}</span>
              {item.name === 'Notifications' && (
                <span className="absolute top-2 right-1/2 translate-x-4 w-2 h-2 bg-rose-500 rounded-full" />
              )}
            </Link>
          );
        })}
      </div>
    </nav>
  );
};
