import { to } from '../lib/router'
import { useI18n } from '../i18n'

export function Footer() {
  const { t } = useI18n()
  return (
    <footer className="footer">
      <span>{t('GSBlender v{version} · MIT License', { version: '0.1.0' })}</span>
      <span className="footer__links">
        <a {...to('/architecture')}>{t('Architecture')}</a>
        <a {...to('/tools')}>{t('Tool reference')}</a>
        <a href="https://github.com/SaltGardenia/GSBlender" target="_blank" rel="noreferrer">
          GitHub ↗
        </a>
      </span>
    </footer>
  )
}
