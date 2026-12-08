/* ==========================================================================
   Siphon Technical Writeup — Core UI Script
   Handles theme toggle, sticky TOC + IntersectionObserver, mobile TOC dialog,
   reading progress, interactive knowledge checks, and code copy buttons.
   Zero external dependencies.
   ========================================================================== */

const STORAGE_KEY = 'siphon-theme';
const THEME_COLORS = {
  light: '#f7f5ee',
  dark: '#232321',
};

function applyTheme(theme, persist = false) {
  const normalized = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.dataset.theme = normalized;

  const metaTheme = document.querySelector('meta[name="theme-color"]');
  if (metaTheme) {
    metaTheme.setAttribute('content', THEME_COLORS[normalized]);
  }

  const toggleBtn = document.getElementById('theme-toggle');
  if (toggleBtn) {
    const isDark = normalized === 'dark';
    toggleBtn.setAttribute('aria-pressed', String(isDark));
    toggleBtn.setAttribute(
      'aria-label',
      isDark ? 'Switch to light paper theme' : 'Switch to dark charcoal theme',
    );
    const label = toggleBtn.querySelector('.theme-label');
    if (label) {
      label.textContent = isDark ? 'Light' : 'Dark';
    }
  }

  if (persist) {
    try {
      localStorage.setItem(STORAGE_KEY, normalized);
    } catch {
      // Ignore storage quota or private-browsing errors.
    }
  }
}

function initThemeToggle() {
  const current = document.documentElement.dataset.theme || 'light';
  applyTheme(current, false);

  const toggleBtn = document.getElementById('theme-toggle');
  if (toggleBtn) {
    toggleBtn.addEventListener('click', () => {
      const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      applyTheme(next, true);
    });
  }

  const media = window.matchMedia('(prefers-color-scheme: dark)');
  media.addEventListener('change', (event) => {
    let saved = null;
    try {
      saved = localStorage.getItem(STORAGE_KEY);
    } catch {
      saved = null;
    }
    if (!saved) {
      applyTheme(event.matches ? 'dark' : 'light', false);
    }
  });
}

function initReadingProgress() {
  const bar = document.getElementById('reading-progress');
  if (!bar) return;

  let ticking = false;
  const update = () => {
    ticking = false;
    const doc = document.documentElement;
    const maxScroll = doc.scrollHeight - window.innerHeight;
    if (maxScroll <= 0) {
      bar.style.width = '0%';
      return;
    }
    const pct = Math.min(100, Math.max(0, (window.scrollY / maxScroll) * 100));
    bar.style.width = `${pct.toFixed(2)}%`;
  };

  window.addEventListener(
    'scroll',
    () => {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(update);
      }
    },
    { passive: true },
  );
  update();
}

function initTocAndDrawer() {
  const desktopNav = document.getElementById('toc');
  const drawer = document.getElementById('toc-drawer');
  const drawerBody = document.getElementById('toc-drawer-body');
  const openBtn = document.getElementById('toc-open-btn');
  const closeBtn = document.getElementById('toc-close-btn');
  const mobileLabel = document.getElementById('mobile-section-label');

  // Mirror desktop TOC list into the mobile drawer so there is one source of truth.
  if (desktopNav && drawerBody) {
    const list = desktopNav.querySelector('.toc-list');
    if (list) {
      const cloned = list.cloneNode(true);
      drawerBody.innerHTML = '';
      drawerBody.appendChild(cloned);
    }
  }

  const allTocLinks = Array.from(document.querySelectorAll('.toc-link[href^="#"]'));
  const headings = Array.from(document.querySelectorAll('article.essay h2[id], article.essay h3[id]'));

  if (headings.length > 0 && allTocLinks.length > 0) {
    const setActive = (id) => {
      let activeText = '';
      for (const link of allTocLinks) {
        const matches = link.getAttribute('href') === `#${id}`;
        if (matches) {
          link.setAttribute('aria-current', 'location');
          if (!activeText) activeText = link.textContent.trim();
        } else {
          link.removeAttribute('aria-current');
        }
      }
      if (mobileLabel && activeText) {
        mobileLabel.textContent = activeText;
      }
    };

    // Track visible headings with IntersectionObserver and pick the topmost active one.
    const visible = new Set();
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            visible.add(entry.target.id);
          } else {
            visible.delete(entry.target.id);
          }
        }

        if (visible.size > 0) {
          const firstVisible = headings.find((h) => visible.has(h.id));
          if (firstVisible) {
            setActive(firstVisible.id);
            return;
          }
        }

        // Fallback: last heading above the top quarter of the viewport.
        const cutoff = window.scrollY + window.innerHeight * 0.28;
        let lastAbove = headings[0];
        for (const heading of headings) {
          const top = heading.getBoundingClientRect().top + window.scrollY;
          if (top <= cutoff) {
            lastAbove = heading;
          } else {
            break;
          }
        }
        if (lastAbove) {
          setActive(lastAbove.id);
        }
      },
      {
        rootMargin: '-8% 0px -68% 0px',
        threshold: 0,
      },
    );

    for (const heading of headings) {
      observer.observe(heading);
    }

    setActive(headings[0].id);
  }

  // Mobile <dialog> drawer interactions
  if (drawer && openBtn) {
    openBtn.addEventListener('click', () => {
      if (typeof drawer.showModal === 'function') {
        drawer.showModal();
      } else {
        drawer.setAttribute('open', '');
      }
    });

    const closeDrawer = () => {
      if (typeof drawer.close === 'function') {
        drawer.close();
      } else {
        drawer.removeAttribute('open');
      }
    };

    if (closeBtn) {
      closeBtn.addEventListener('click', closeDrawer);
    }

    drawer.addEventListener('click', (event) => {
      // Close when clicking the backdrop outside the dialog box
      const rect = drawer.getBoundingClientRect();
      const clickedOutside =
        event.clientX < rect.left ||
        event.clientX > rect.right ||
        event.clientY < rect.top ||
        event.clientY > rect.bottom;
      if (clickedOutside) {
        closeDrawer();
      }
    });

    drawer.addEventListener('click', (event) => {
      const target = event.target;
      if (target instanceof HTMLElement && target.closest('a.toc-link')) {
        closeDrawer();
      }
    });
  }
}

async function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const textarea = document.createElement('textarea');
  textarea.value = text;
  textarea.setAttribute('readonly', '');
  textarea.style.position = 'fixed';
  textarea.style.opacity = '0';
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand('copy');
  document.body.removeChild(textarea);
}

function initCopyButtons() {
  const buttons = document.querySelectorAll('.copy-btn');
  for (const btn of buttons) {
    btn.addEventListener('click', async () => {
      const wrap = btn.closest('.code-wrap');
      const code = wrap?.querySelector('pre.code-block code');
      if (!code) return;

      try {
        await copyText(code.textContent.trim());
        btn.dataset.copied = 'true';
        btn.textContent = 'Copied';
        window.setTimeout(() => {
          delete btn.dataset.copied;
          btn.textContent = 'Copy';
        }, 1800);
      } catch {
        btn.textContent = 'Failed';
        window.setTimeout(() => {
          btn.textContent = 'Copy';
        }, 1800);
      }
    });
  }
}

document.addEventListener('DOMContentLoaded', () => {
  initThemeToggle();
  initReadingProgress();
  initTocAndDrawer();
  initCopyButtons();
});
