# Практика 3: Behavior Cloning для PandaPickCube

Кодинцев Алексей, ФКН ВГУ

Делал на базе учебного репозитория курса (оригинальный README оставил в `COURSE_README.md`). Задача простая по формулировке: робот Franka Panda должен взять кубик и перенести его в цель, а рулит им BC-модель, которая видит только картинку 84x84 с камеры на гриппере. Опорный RL-эксперт собирает успешные демонстрации в формат LeRobot, потом на них учится модель и проверяется на 50 эпизодах.

## Что я дописал в коде

Закрыл TODO из уроков 3–6:
- `visualize_episode.py` — загрузка `episode_XXXX.npz`, вывод форм `obs`/`actions` и отрисовка кадров 0, 10, 20, 30.
- `collect_data.py` — дописал схему `LeRobotWriter` (`observation.state` 8D, `action` 8D, видео `observation.images.front` 84x84x3) и запись каждого шага с задачей `"pick and place cube"`.
- `train_bc.py` — шаг обучения `train_step` (обнуление градиентов, MSE, backward, step).
- `inference.py` — `run_episode_bc`: перевожу кадр HWC uint8 в CHW float32 `/ 255` (без ImageNet-нормализации), предсказываю действие под `torch.no_grad()` и шагаю в среде.
- `train_bc.ipynb` — поправил ссылку на репозиторий курса в Colab-ноутбуке.

Тесты (`pytest`, 10 штук) проходят.

## Запуск

В Docker (или локально с `pip install -r requirements.txt` и `MUJOCO_GL=egl`):

```bash
./scripts/run_container.sh
pytest

# сбор датасетов
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 1000 --save_dir dataset/train_1k --only_success --seed 42 --format lerobot
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 --save_dir dataset/eval --only_success --seed 100 --format lerobot

# обучение
python3 train_bc.py --train_dir dataset/train_1k --eval_dir dataset/eval --exp_name bc_1k --epochs 100 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4

# оценка (50 эпизодов, seed 999)
python3 inference.py --checkpoint logs/bc_1k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint logs/bc_10k/checkpoints/best.pt --model bc --episodes 50 --seed 999
python3 inference.py --checkpoint checkpoints/rl_expert.pt --model rl --episodes 50 --seed 999
```

Сами датасеты и тяжёлые веса BC-моделей в гит не клал, оставил только исходный `checkpoints/rl_expert.pt`.

## Сбор датасетов

Сохранял только успешные эпизоды эксперта, с разными seed, чтобы train и eval не пересекались:

| Датасет | Seed | Эпизодов | Как прошло |
|---|---:|---:|---|
| `train_1k` | 42 | 1000 | 1009 попыток, SR эксперта 99.1%, 44 895 кадров, в среднем 45 шагов |
| `eval` | 100 | 200 | 203 попытки, SR эксперта 98.5%, 9 686 кадров, в среднем 48 шагов |
| `train_10k` | 43 | 10 000 | взял готовый из материалов курса |

## Обучение и чекпоинты

Для сравнения `bc_1k` и `bc_10k` я взял готовые чекпоинты курса и вытащил метрики прямо из `best.pt` и `last.pt` (100 эпох):

| Метрика | `bc_1k` | `bc_10k` |
|---|---:|---:|
| Финальный train loss (эп. 100) | 0.001719 | 0.001719 |
| Финальный eval loss (эп. 100) | 0.034411 | 0.018183 |
| Лучший eval loss | 0.033987 (эп. 92) | 0.018064 (эп. 97) |

По цифрам сразу видно: на train обе модели сходятся одинаково, а на eval у `bc_10k` ошибка почти в два раза ниже. Переобучения к концу почти нет, разница между лучшей и сотой эпохой меньше 2%.

## Результаты rollout (50 эпизодов, seed 999)

Прогонял на CPU с лимитом 600 шагов. Полные логи лежат в `results/rollout_bc_1k.txt`, `results/rollout_bc_10k.txt` и `results/rollout_rl_expert.txt`.

| Модель | Вход | Данных | Лучший eval loss | SR (50 эп.) | Ср. шагов (успех) | Основные ошибки |
|---|---|---|---:|---:|---:|---|
| `bc_1k` | Image 84x84 | 1 000 эп. | 0.0340 | 37/50 (74%) | 135.4 | `cube dropped after lift` (13/13) |
| `bc_10k` | Image 84x84 | 10 000 эп. | 0.0181 | 48/50 (96%) | 104.5 | `target not reached` (2/2) |
| RL expert | Privileged state | RL | — | 49/50 (98%) | 48.8 | `cube not lifted` (1/1) |

Все провалы упираются в таймаут 600 шагов. Проваленные эпизоды: у `bc_1k` — 2, 4, 7, 10, 12, 22, 26, 29, 34, 37, 39, 44, 46; у `bc_10k` — 13, 37; у эксперта — 8.

## Коротко по вопросам из урока

- **Рост данных и SR.** Данных стало в 10 раз больше, а SR вырос с 74% до 96% (в 1.3 раза). Пропорционального роста тут и не будет, потому что есть потолок в 100%. Показательнее смотреть на число провалов: оно упало с 13 до 2, то есть в 6.5 раза.
- **Eval loss и SR.** Обе метрики лучше у `bc_10k`, порядок совпал, но eval loss упал в 1.9 раза, а число ошибок в симуляторе — в 6.5 раза.
- **Почему RL-эксперт выше.** Эксперт напрямую видит точные координаты кубика, цели и суставов (и проходит эпизод в среднем за 48.8 шага против 104.5 у `bc_10k`), а BC-модель вытаскивает всё из картинки 84x84 и вообще учится копировать этого же эксперта. Так что 49/50 — это просто потолок сверху.
- **Чему верить при расхождении.** Однозначно SR. Eval loss считается на кадрах эксперта, где модель не сталкивается с последствиями собственных мелких промахов. В реальном rollout ошибки копятся шаг за шагом, что хорошо видно на `bc_1k`: она уверенно поднимает кубик, но в 13 случаях роняет его по дороге к цели.
