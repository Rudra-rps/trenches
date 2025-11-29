import { Search, Menu } from 'lucide-react';
import { Input } from '@/components/ui/input';
import { useStore } from '@/store/useStore';
import { Link } from 'react-router-dom';

interface TopBarProps {
  title?: string;
  showSearch?: boolean;
}

export const TopBar = ({ title = 'Home', showSearch = true }: TopBarProps) => {
  const { searchQuery, setSearchQuery } = useStore();

  return (
    <div className="sticky top-0 z-10 bg-background/80 backdrop-blur border-b border-border p-3 md:p-4">
      <div className="flex items-center justify-between gap-3">
        {/* Mobile Logo */}
        <Link to="/" className="md:hidden flex items-center gap-2">
          <div className="w-8 h-8 bg-gradient-to-br from-trenches-green to-emerald-400 rounded-lg flex items-center justify-center">
            <span className="text-white font-bold text-sm">T</span>
          </div>
        </Link>
        
        <h1 className="text-lg md:text-xl font-bold flex-1 md:flex-none">{title}</h1>
        
        {showSearch && (
          <div className="relative w-full max-w-[200px] md:max-w-[320px]">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 text-muted-foreground" size={18} />
            <Input
              placeholder="Search"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="pl-10 md:pl-12 bg-secondary border-none rounded-full text-sm h-9 md:h-10"
            />
          </div>
        )}
      </div>
    </div>
  );
};