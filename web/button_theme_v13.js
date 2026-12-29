/** BART Cinema V13.11 unified button appearance.
 * Appearance only: does not intercept clicks, modify state or serialize widgets.
 * Installed inside each panel's ShadowRoot after the panel renders.
 */
const BUTTON_THEME_CSS = `
:host{--bart-ring:linear-gradient(112deg,#38bdf8 0%,#818cf8 42%,#c084fc 70%,#f43f5e 100%);}
button:not(.arrows button):not(.lang button):not([id=cz]):not([id=en]):not([data-outline]) {
  border:1px solid transparent !important;
  border-radius:9px !important;
  background:linear-gradient(#252b3e,#252b3e) padding-box,var(--bart-ring) border-box !important;
  color:#e7edff !important;
  box-shadow:0 0 8px #818cf822;
  transition:background .16s ease,color .16s ease,box-shadow .16s ease !important;
}
button:not(:disabled):hover:not(.lang button):not([id=cz]):not([id=en]){
  box-shadow:0 0 12px #818cf855 !important;
}
/* ON/OFF use identical thin multicolour ring; only fill changes. */
button.master,button.bart-state-button,button[data-on],button[data-active],button.switch,
button.toggle,button[id=video-on],button[id=audio-on],button[id=loop],button[aria-pressed]:not([id=cz]):not([id=en]){
  background:linear-gradient(#40282f,#40282f) padding-box,var(--bart-ring) border-box !important;
  color:#ffced1 !important;
  font-weight:800 !important;
}
button.master[data-on=true],button.bart-state-button[data-active=true],button[data-on=true],
button[data-active=true],button.switch[data-on=true],button.toggle[data-active=true],
button[aria-pressed=true]:not([id=cz]):not([id=en]){
  background:linear-gradient(#1b4835,#1b4835) padding-box,var(--bart-ring) border-box !important;
  color:#b8fbd5 !important;
  box-shadow:0 0 12px #34d39930 !important;
}
button[data-state=running]{background:linear-gradient(#303c62,#303c62) padding-box,var(--bart-ring) border-box !important;color:#dce4ff !important}
button[data-state=done],button[data-state=approved]{background:linear-gradient(#1b4835,#1b4835) padding-box,var(--bart-ring) border-box !important;color:#b8fbd5 !important}
button[data-state=error],button[data-state=rejected]{background:linear-gradient(#482830,#482830) padding-box,var(--bart-ring) border-box !important;color:#ffd2d4 !important}
/* Distinct actions retain their role and existing labels. */
button.approve,button[data-action=APPROVE]{background:linear-gradient(#1b4835,#1b4835) padding-box,var(--bart-ring) border-box !important;color:#b8fbd5 !important;font-weight:800 !important}
button.reject,button[data-action=REJECT],button[id=stop]{background:linear-gradient(#482830,#482830) padding-box,var(--bart-ring) border-box !important;color:#ffd2d4 !important;font-weight:800 !important}
button.run,button.action,button.go,button[id=play],button[id=all],button[data-action=EXPORT]{font-weight:800 !important}
button:disabled{opacity:.48 !important;cursor:not-allowed !important;box-shadow:none !important}
button:focus-visible{outline:2px solid #d6cbff !important;outline-offset:2px}
@media (prefers-reduced-motion:reduce){button{transition:none !important}}
`;
export function installBartButtonTheme(shadow){
  if(!shadow || shadow.querySelector('style[data-bart-button-theme]'))return;
  const style=document.createElement('style');
  style.setAttribute('data-bart-button-theme','v13.11');
  style.textContent=BUTTON_THEME_CSS;
  shadow.appendChild(style);
}
