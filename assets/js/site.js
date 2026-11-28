/*
 * @file    site.js
 * @brief   UPPEHCFs-TDSE website: theme toggle, section reveal, progress bar, back-to-top, copy buttons, tabbed panels,
 *          image lightbox, mobile menu.
 * @author  Amadou DIALLO (PhD, CELIA)
 * @copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
 */
(function () {
  const root = document.documentElement;
  // theme: saved choice, otherwise the system preference
  const saved = localStorage.getItem('uppe-theme');
  if (saved === 'dark' || (!saved && window.matchMedia('(prefers-color-scheme: dark)').matches)) root.classList.add('dark');
  document.addEventListener('DOMContentLoaded', () => {
    const t = document.getElementById('theme-toggle');
    if (t) t.addEventListener('click', () => { root.classList.toggle('dark'); localStorage.setItem('uppe-theme', root.classList.contains('dark') ? 'dark' : 'light'); });

    // sections fade in when they enter the viewport
    const io = 'IntersectionObserver' in window ? new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('visible'); io.unobserve(e.target); } }), { threshold: 0.06 }) : null;
    document.querySelectorAll('section').forEach((s) => (io ? io.observe(s) : s.classList.add('visible')));

    // reading progress and back-to-top
    const bar = document.querySelector('.progress-bar'), top = document.querySelector('.back-to-top');
    const onScroll = () => {
      const h = document.documentElement.scrollHeight - innerHeight;
      if (bar) bar.style.width = (h > 0 ? (scrollY / h) * 100 : 0) + '%';
      if (top) top.classList.toggle('visible', scrollY > 600);
    };
    addEventListener('scroll', onScroll, { passive: true }); onScroll();
    if (top) top.addEventListener('click', () => scrollTo({ top: 0, behavior: 'smooth' }));

    // copy buttons on code blocks
    document.querySelectorAll('pre').forEach((pre) => {
      const b = document.createElement('button'); b.className = 'copy'; b.type = 'button'; b.textContent = 'copy';
      b.addEventListener('click', () => {
        const text = (pre.querySelector('code') || pre).innerText.replace(/\n$/, '');
        navigator.clipboard.writeText(text).then(() => { b.textContent = 'copied'; b.classList.add('ok'); setTimeout(() => { b.textContent = 'copy'; b.classList.remove('ok'); }, 1400); });
      });
      pre.appendChild(b);
    });

    // tabbed panels: <div class="tabset"><div class="tab-panel" data-title="…">…</div>…</div>
    document.querySelectorAll('.tabset').forEach((ts) => {
      const panels = [...ts.querySelectorAll(':scope > .tab-panel')];
      const barEl = document.createElement('div'); barEl.className = 'tab-bar';
      panels.forEach((p, i) => {
        const b = document.createElement('button'); b.type = 'button'; b.textContent = p.dataset.title || 'Tab ' + (i + 1);
        b.addEventListener('click', () => { panels.forEach((q, j) => { q.classList.toggle('on', j === i); barEl.children[j].classList.toggle('on', j === i); }); });
        barEl.appendChild(b);
      });
      ts.prepend(barEl);
      if (panels.length) { panels[0].classList.add('on'); barEl.children[0].classList.add('on'); }
    });

    // lightbox on figures
    const lb = document.createElement('div'); lb.className = 'lightbox'; lb.innerHTML = '<img alt="">'; document.body.appendChild(lb);
    lb.addEventListener('click', () => lb.classList.remove('on'));
    document.querySelectorAll('figure img').forEach((im) => im.addEventListener('click', () => { lb.firstChild.src = im.src; lb.firstChild.alt = im.alt; lb.classList.add('on'); }));
    addEventListener('keydown', (e) => { if (e.key === 'Escape') { lb.classList.remove('on'); document.body.classList.remove('menu-open'); } });

    // mobile menu
    const mb = document.getElementById('menu-btn');
    if (mb) mb.addEventListener('click', () => document.body.classList.toggle('menu-open'));
    document.querySelectorAll('.side-nav a').forEach((a) => a.addEventListener('click', () => document.body.classList.remove('menu-open')));
  });
})();
