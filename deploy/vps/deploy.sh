#!/usr/bin/env bash
set -euo pipefail

# Общий скрипт деплоя на VPS с Docker (Ubuntu-подобная система с systemd).
#
# ЧЕСТНО: не проверен вживую — на момент написания (Фаза 7) нет арендованного VPS
# (см. TODO.md, тот же честный статус, что у BybitBroker в Фазе 6). Перед первым
# реальным использованием прогнать на тестовом сервере и свериться с фактическим
# поведением (особенно: права sudo, версия docker compose, systemd доступен).
#
# Предположения:
#   - Ubuntu-подобная ОС с systemd, пользователь имеет sudo.
#   - SSH-доступ этого хоста к приватному репозиторию (git@github.com:...).
#   - .env на сервере создаётся ВРУЧНУЮ (см. .env.example) — секреты не хранятся
#     в репозитории и не создаются этим скриптом.
#
# Использование:
#   TRADINGBOT_REPO_URL=git@github.com:newUserOnGit/botForTrade.git ./deploy.sh

REPO_URL="${TRADINGBOT_REPO_URL:?Задайте TRADINGBOT_REPO_URL (git@github.com:.../botForTrade.git)}"
DEPLOY_DIR="${TRADINGBOT_DEPLOY_DIR:-/opt/tradingbot}"
BRANCH="${TRADINGBOT_BRANCH:-main}"

if ! command -v docker >/dev/null 2>&1; then
    echo "Docker не найден — устанавливаю (get.docker.com)..."
    curl -fsSL https://get.docker.com | sh
fi
sudo systemctl enable --now docker

if [ ! -d "$DEPLOY_DIR/.git" ]; then
    echo "Клонирую $REPO_URL ($BRANCH) в $DEPLOY_DIR..."
    sudo mkdir -p "$DEPLOY_DIR"
    sudo chown "$(id -u):$(id -g)" "$DEPLOY_DIR"
    git clone --branch "$BRANCH" "$REPO_URL" "$DEPLOY_DIR"
else
    echo "Обновляю $DEPLOY_DIR..."
    git -C "$DEPLOY_DIR" fetch origin "$BRANCH"
    git -C "$DEPLOY_DIR" checkout "$BRANCH"
    git -C "$DEPLOY_DIR" reset --hard "origin/$BRANCH"
fi

cd "$DEPLOY_DIR"

if [ ! -f .env ]; then
    echo "ВНИМАНИЕ: $DEPLOY_DIR/.env не найден — создайте его из .env.example"
    echo "(BYBIT_API_KEY/SECRET, TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID) перед первым запуском."
    echo "Продолжаю без него: бот стартует в dry-run, без Telegram, пока .env не появится."
fi

mkdir -p data/raw reports db logs

echo "Собираю образ и поднимаю контейнер..."
docker compose build
docker compose up -d --remove-orphans

echo "Устанавливаю systemd unit'ы (systemctl start/stop tradingbot + дневной таймер)..."
sudo cp deploy/systemd/tradingbot.service /etc/systemd/system/tradingbot.service
sudo cp deploy/systemd/tradingbot-daily-report.service /etc/systemd/system/tradingbot-daily-report.service
sudo cp deploy/systemd/tradingbot-daily-report.timer /etc/systemd/system/tradingbot-daily-report.timer
sudo systemctl daemon-reload
sudo systemctl enable tradingbot.service
sudo systemctl enable --now tradingbot-daily-report.timer

cat <<'EOF'

Готово.
  Логи:        docker compose logs -f
  Healthcheck: docker compose exec bot tradingbot ops healthcheck
  Статус:      systemctl status tradingbot tradingbot-daily-report.timer

ВАЖНО: command в docker-compose.yml по умолчанию ["--help"] — отредактируйте его
на сервере под свой режим, например ["live", "run"] для paper (dry-run).

Для РЕАЛЬНОЙ торговли (--live) команда требует интерактивного ввода символа
инструмента для подтверждения (см. cli.py::live_run) — это осознанный
предохранитель проекта (CLAUDE.md), его нельзя запускать через `docker compose
up -d` или systemd unit без присмотра человека. Не добавляйте --live в
docker-compose.yml command для автозапуска.
EOF
