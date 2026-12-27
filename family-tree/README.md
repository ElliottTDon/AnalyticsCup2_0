# Tong family tree

Interactive ten-generation family-history view for Elliott Tong of Doncaster, Leeds and London, born 25 August 1998. Built from public records only. Other people named Elliott Tong, including Elliott Jake Tong of Munich (4 May 2005), are excluded.

Canonical repo and live host: https://github.com/ElliottTDon/family-tree

**Live site:** https://elliotttdon.github.io/family-tree/

This folder is a copy kept with the Analytics Cup workspace. Open `index.html` in a browser, or serve the folder:

```bash
python3 -m http.server 8765 --directory family-tree
```

Then visit http://localhost:8765

The places map shows county boundaries and town names, and can be zoomed and panned. The fan and pedigree default to 10 generations. Empty outer wedges are merged so the chart is not a raw 512-slot grid. The pedigree packs occupied leaves instead of using `2^9` row height. The tree root can be switched between Elliott Tong and Harry Tong; both share the same parents, so the ancestral fan stays the same while the centre person and brother labels change. The choice is kept in the `root` query string (`?root=harry`).

Lines that reach generation 10 from Elliott are the Tong, Suddaby and Hobson ancestors through James Bernard Tong → George David Tong → Suddaby Tong → David Tong of Welwick → David Tong of Great Limber: William Tong and Ann Smith of Immingham, Sarah Suddaby of Welwick, and William Hopson and Mary Homshaw of Easington. Cook, Jackson and Calvert lines are shorter. Tracey Jane Smith was born on 24 October 1966. Her parents, Arthur E Smith and Helen Dobbs, are attached as Probable.

Street addresses of living people are omitted. Passport, bank and medical files are not used.
