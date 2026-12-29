"""Puts the website on GitHub Pages: https://rudra-rps.github.io/trenches/

Run from the project folder:
  python deploy/publish.py           publish the pages and their music
  python deploy/publish.py --check   only say whether the website is up to date

GitHub serves the branch gh-pages. This writes that branch and nothing else: your own
branches, your files and anything you have not committed stay as they are."""
import argparse, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FEED = ROOT / 'ui-ideas' / 'feed'
FILES = ('index.html', 'play.html', 'real-run.html', 'trenches-feed.html', 'band.mp3')
BRANCH = 'refs/heads/gh-pages'
SITE = 'https://rudra-rps.github.io/trenches/'


def git(*args, data=b''):
    """Runs one git command in the project and returns what it prints. Stops with git's own message if it fails."""
    try:
        r = subprocess.run(['git', *args], cwd=ROOT, input=data, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        sys.exit(f'git {args[0]} did not finish within 2 minutes. Check your connection and try again.')
    if r.returncode:
        sys.exit(f'git {args[0]} failed: {r.stderr.decode(errors="replace").strip()}')
    return r.stdout.decode().strip()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='only say whether the website is up to date')
    p.add_argument('-m', '--message', default='Publish the website', help='commit message')
    args = p.parse_args()

    missing = [n for n in FILES if not (FEED / n).is_file()]
    if missing:
        sys.exit(f'Not built yet: {", ".join(missing)}. Run: python ui-ideas/feed/build.py (band.py for band.mp3)')
    files = {n: (FEED / n).read_bytes() for n in FILES}
    files['.nojekyll'] = b''  # tells GitHub to serve the files as they are
    tree = git('mktree', data=''.join(
        f'100644 blob {git("hash-object", "-w", "--stdin", data=body)}\t{name}\n' for name, body in files.items()).encode())

    online = git('ls-remote', 'origin', BRANCH).split('\t')[0]  # empty before the first time
    if online:
        git('fetch', '--quiet', 'origin', online)
    if online and git('rev-parse', f'{online}^{{tree}}') == tree:
        return print('The website is up to date:', SITE)
    if args.check:
        return print('The website is not up to date. To publish: python deploy/publish.py')
    commit = git('commit-tree', tree, *(('-p', online) if online else ()), '-m', args.message)
    git('push', '--quiet', 'origin', f'{commit}:{BRANCH}')
    print('Published', ', '.join(FILES))
    print('Live in about a minute:', SITE)


if __name__ == '__main__':
    main()
