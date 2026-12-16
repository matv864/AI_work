-- ============================================
-- ПРАКТИКА № 5
-- ФИО: Иванов Матвей, подгруппа 1
-- Проект: разбор собственных партий в домино
-- СУБД: MySQL 8 / InnoDB (на стенде SELECT VERSION() вернул 26.10.0)
-- ============================================
--
-- Как запускать в DBeaver
-- 1. Сначала целиком выполнить ivanov_lab04.sql.
--    Этот скрипт читает p2_student_demo_restore и не трогает p2_student_demo.
--    В копии после практики 4 партия 1 уже draw, круг ошибки партии 16 равен 32.
--    Рейтинг и часы партий 1 и 2 практика 4 не меняла.
-- 2. Подключение администратора. Выключить Auto-commit.
-- 3. Выделить файл до метки КОНЕЦ ЗАДАНИЙ 1-3 и выполнить как скрипт (Alt+X).
--    Повторный запуск удаляет только учебные схемы p5_lab05_work и p5_lab05_backup.
-- 4. Задание 4 ниже этой метки не запускать вместе с заданиями 1-3.
--    Там два подключения. Блоки подписаны, каким аккаунтом их выполнять.
--    Ожидаемый отказ — ошибка 1142. Её нужно получить отдельным запуском, не глушить.
--
-- Пароль учебного аккаунта в файл не записан.
-- В блоке A подставьте свой локальный пароль вместо <локальный_пароль> и не копируйте его в отчёт.


-- ============================================
-- Задание 1. Аудит целостности
-- Правило: у каждой партии есть существующий соперник.
-- Риск: party.opponent_id указывает в пустоту, и отчёт по соперникам теряет партию.
-- Защита уже стоит: games.opponent_id -> opponents.opponent_id.
-- Внешний ключ не проверяет смысл результата (win / draw / loss). Отдельного CHECK нет.
-- Схема проверки: p2_student_demo_restore. Аккаунт: администратор.
-- ============================================

-- Ожидание: 0 строк. Пустой результат и есть пройденная проверка.
SELECT g.game_id, g.opponent_id
FROM p2_student_demo_restore.games AS g
LEFT JOIN p2_student_demo_restore.opponents AS o
    ON o.opponent_id = g.opponent_id
WHERE o.opponent_id IS NULL;

-- В определении видны CONSTRAINT games_ibfk_2 и REFERENCES `opponents`.
SHOW CREATE TABLE p2_student_demo_restore.games;


-- ============================================
-- Задание 2. Один запрос и план до/после индекса
-- Рабочая копия p5_lab05_work, чтобы не менять схему практики 4.
-- Запрос: партии соперника 1 за сентябрь 2026.
-- У таблицы уже есть индекс opponent_id (его создал внешний ключ) и первичный ключ.
-- Составной (opponent_id, game_date) подходит под равенство по сопернику и диапазон дат.
-- Индекс по одной дате для этого фильтра хуже: соперник не входит в левый префикс.
-- ============================================

DROP DATABASE IF EXISTS p5_lab05_backup;
DROP DATABASE IF EXISTS p5_lab05_work;
CREATE DATABASE p5_lab05_work CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE p5_lab05_work;

CREATE TABLE players LIKE p2_student_demo_restore.players;
CREATE TABLE opponents LIKE p2_student_demo_restore.opponents;
CREATE TABLE starts LIKE p2_student_demo_restore.starts;
INSERT INTO players SELECT * FROM p2_student_demo_restore.players;
INSERT INTO opponents SELECT * FROM p2_student_demo_restore.opponents;
INSERT INTO starts SELECT * FROM p2_student_demo_restore.starts;

CREATE TABLE games LIKE p2_student_demo_restore.games;
CREATE TABLE opponent_club LIKE p2_student_demo_restore.opponent_club;
CREATE TABLE opponent_comment LIKE p2_student_demo_restore.opponent_comment;
CREATE TABLE player_opponents LIKE p2_student_demo_restore.player_opponents;
INSERT INTO games SELECT * FROM p2_student_demo_restore.games;
INSERT INTO opponent_club SELECT * FROM p2_student_demo_restore.opponent_club;
INSERT INTO opponent_comment SELECT * FROM p2_student_demo_restore.opponent_comment;
INSERT INTO player_opponents SELECT * FROM p2_student_demo_restore.player_opponents;

ALTER TABLE games
    ADD CONSTRAINT games_ibfk_1 FOREIGN KEY (player_id) REFERENCES players (player_id),
    ADD CONSTRAINT games_ibfk_2 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id),
    ADD CONSTRAINT games_ibfk_3 FOREIGN KEY (start_id) REFERENCES starts (start_id);
ALTER TABLE opponent_club
    ADD CONSTRAINT opponent_club_ibfk_1 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);
ALTER TABLE opponent_comment
    ADD CONSTRAINT opponent_comment_ibfk_1 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);
ALTER TABLE player_opponents
    ADD CONSTRAINT player_opponents_ibfk_1 FOREIGN KEY (player_id) REFERENCES players (player_id),
    ADD CONSTRAINT player_opponents_ibfk_2 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);

-- До индекса: PRIMARY, player_id, opponent_id, start_id.
SHOW INDEX FROM games;

-- План до индекса. На 25 строках оптимизатор может выбрать полный просмотр:
-- чтение всей таблицы дешевле, чем ходьба по индексу. Это нормальный план, не ошибка.
EXPLAIN FORMAT=TRADITIONAL
SELECT game_id, game_date, result, first_mistake_round
FROM games
WHERE opponent_id = 1
  AND game_date >= '2026-09-01'
  AND game_date < '2026-10-01'
ORDER BY game_id;

-- Ожидание, 4 строки в этом порядке:
-- 1  2026-09-02 draw 18
-- 2  2026-09-05 win  NULL
-- 7  2026-09-12 loss 27
-- 13 2026-09-21 loss 29
-- result партии 1 равен draw, потому что копия взята после зафиксированной правки практики 4.
SELECT game_id, game_date, result, first_mistake_round
FROM games
WHERE opponent_id = 1
  AND game_date >= '2026-09-01'
  AND game_date < '2026-10-01'
ORDER BY game_id;

CREATE INDEX idx_games_opponent_date ON games (opponent_id, game_date);

-- План после индекса. Сравнивать type, possible_keys, key, rows.
-- Индекс может появиться в key как idx_games_opponent_date.
-- Если key остался NULL или PRIMARY, таблица слишком мала, и ускорения план не обещает.
-- Смысл запроса тот же, поэтому строки ниже обязаны совпасть с выборкой до индекса.
EXPLAIN FORMAT=TRADITIONAL
SELECT game_id, game_date, result, first_mistake_round
FROM games
WHERE opponent_id = 1
  AND game_date >= '2026-09-01'
  AND game_date < '2026-10-01'
ORDER BY game_id;

SELECT game_id, game_date, result, first_mistake_round
FROM games
WHERE opponent_id = 1
  AND game_date >= '2026-09-01'
  AND game_date < '2026-10-01'
ORDER BY game_id;

SHOW INDEX FROM games;


-- ============================================
-- Задание 3. Две зафиксированные правки и точечное восстановление
-- p5_lab05_backup — снимок p5_lab05_work после индекса и до инцидента.
-- Партия 1, законная правка: clock_left_sec 95 -> 100.
-- Партия 2, ошибочная, но допустимая типу: opponent_rating -> 500.
-- Обратно из снимка возвращается только рейтинг партии 2.
-- ============================================

CREATE DATABASE p5_lab05_backup CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE p5_lab05_backup;

CREATE TABLE players LIKE p5_lab05_work.players;
CREATE TABLE opponents LIKE p5_lab05_work.opponents;
CREATE TABLE starts LIKE p5_lab05_work.starts;
INSERT INTO players SELECT * FROM p5_lab05_work.players;
INSERT INTO opponents SELECT * FROM p5_lab05_work.opponents;
INSERT INTO starts SELECT * FROM p5_lab05_work.starts;

CREATE TABLE games LIKE p5_lab05_work.games;
CREATE TABLE opponent_club LIKE p5_lab05_work.opponent_club;
CREATE TABLE opponent_comment LIKE p5_lab05_work.opponent_comment;
CREATE TABLE player_opponents LIKE p5_lab05_work.player_opponents;
INSERT INTO games SELECT * FROM p5_lab05_work.games;
INSERT INTO opponent_club SELECT * FROM p5_lab05_work.opponent_club;
INSERT INTO opponent_comment SELECT * FROM p5_lab05_work.opponent_comment;
INSERT INTO player_opponents SELECT * FROM p5_lab05_work.player_opponents;

ALTER TABLE games
    ADD CONSTRAINT games_ibfk_1 FOREIGN KEY (player_id) REFERENCES players (player_id),
    ADD CONSTRAINT games_ibfk_2 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id),
    ADD CONSTRAINT games_ibfk_3 FOREIGN KEY (start_id) REFERENCES starts (start_id);
ALTER TABLE opponent_club
    ADD CONSTRAINT opponent_club_ibfk_1 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);
ALTER TABLE opponent_comment
    ADD CONSTRAINT opponent_comment_ibfk_1 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);
ALTER TABLE player_opponents
    ADD CONSTRAINT player_opponents_ibfk_1 FOREIGN KEY (player_id) REFERENCES players (player_id),
    ADD CONSTRAINT player_opponents_ibfk_2 FOREIGN KEY (opponent_id) REFERENCES opponents (opponent_id);

-- До инцидента обе схемы совпадают.
-- Партия 1: рейтинг 1720, часы 95. Партия 2: рейтинг 1715, часы NULL.
SELECT game_id, opponent_id, opponent_rating, clock_left_sec
FROM p5_lab05_work.games
WHERE game_id IN (1, 2)
ORDER BY game_id;

SELECT game_id, opponent_id, opponent_rating, clock_left_sec
FROM p5_lab05_backup.games
WHERE game_id IN (1, 2)
ORDER BY game_id;

-- Законная правка. Ожидание ROW_COUNT = 1.
START TRANSACTION;
UPDATE p5_lab05_work.games
SET clock_left_sec = 100
WHERE game_id = 1
  AND clock_left_sec = 95;
SELECT ROW_COUNT() AS changed_rows;
COMMIT;

-- Ошибочная правка. 500 проходит по типу INT, но это не рейтинг соперника. Ожидание ROW_COUNT = 1.
START TRANSACTION;
UPDATE p5_lab05_work.games
SET opponent_rating = 500
WHERE game_id = 2;
SELECT ROW_COUNT() AS changed_rows;
COMMIT;

-- После инцидента: партия 1 — 1720 и 100, партия 2 — 500 и NULL.
-- Оба COMMIT уже прошли, ROLLBACK их не отменит.
SELECT game_id, opponent_rating, clock_left_sec
FROM p5_lab05_work.games
WHERE game_id IN (1, 2)
ORDER BY game_id;

-- Видны оба отличия от снимка. Чинить нужно только рейтинг партии 2.
SELECT w.game_id,
       w.opponent_rating AS current_rating,
       b.opponent_rating AS backup_rating,
       w.clock_left_sec AS current_clock,
       b.clock_left_sec AS backup_clock
FROM p5_lab05_work.games AS w
JOIN p5_lab05_backup.games AS b ON b.game_id = w.game_id
WHERE w.game_id IN (1, 2)
ORDER BY w.game_id;

START TRANSACTION;
UPDATE p5_lab05_work.games AS w
JOIN p5_lab05_backup.games AS b ON b.game_id = w.game_id
SET w.opponent_rating = b.opponent_rating
WHERE w.game_id = 2
  AND w.opponent_rating = 500;
-- Ожидание: 1. Если не 1, выполнить ROLLBACK и не подтверждать.
SELECT ROW_COUNT() AS changed_rows;
COMMIT;

-- Итог: партия 1 осталась 1720 / 100 (законные часы живы, в снимке по-прежнему 95).
-- Партия 2 снова 1715 / NULL, как в снимке.
SELECT w.game_id,
       w.opponent_rating,
       w.clock_left_sec,
       b.opponent_rating AS backup_rating,
       b.clock_left_sec AS backup_clock
FROM p5_lab05_work.games AS w
JOIN p5_lab05_backup.games AS b ON b.game_id = w.game_id
WHERE w.game_id IN (1, 2)
ORDER BY w.game_id;


-- КОНЕЦ ЗАДАНИЙ 1-3
-- Дальше только задание 4. Весь хвост одним скриптом от root не запускать:
-- проверка читателя должна идти другим подключением, пока право ещё выдано.


-- ============================================
-- Задание 4. Ограниченный доступ
-- Роль: аналитик. Ему можно читать партии и нельзя их менять.
-- Объект: SELECT только на p5_lab05_work.games.
-- Аккаунт: p5_lab05_reader @ 172.18.0.1
-- Этот адрес MySQL видит, когда DBeaver на хосте подключается к порту контейнера.
-- Если новое подключение получит Access denied, выполните SELECT CURRENT_USER()
-- под администратором после неудачной попытки не нужно: в тексте ошибки будет user@host.
-- Создайте аккаунт для того host, который показала ошибка, и замените его в GRANT/REVOKE.
-- ============================================

-- ---------- Блок A. Подключение: администратор ----------
-- Подставьте пароль, выполните только этот блок, затем переходите к блоку B.
-- DROP USER IF EXISTS 'p5_lab05_reader'@'172.18.0.1';
-- CREATE USER 'p5_lab05_reader'@'172.18.0.1' IDENTIFIED BY '<локальный_пароль>';
-- GRANT SELECT ON p5_lab05_work.games TO 'p5_lab05_reader'@'172.18.0.1';
-- SHOW GRANTS FOR 'p5_lab05_reader'@'172.18.0.1';
-- Ожидание SHOW GRANTS:
--   GRANT USAGE ON *.* TO `p5_lab05_reader`@`172.18.0.1`
--   GRANT SELECT ON `p5_lab05_work`.`games` TO `p5_lab05_reader`@`172.18.0.1`

-- ---------- Блок B. Новое подключение: p5_lab05_reader ----------
-- SELECT CURRENT_USER();
-- Ожидание: p5_lab05_reader@172.18.0.1
-- SELECT game_id, result FROM p5_lab05_work.games WHERE game_id = 1;
-- Ожидание: одна строка, game_id = 1, result = draw.
-- Следующую команду выполнить отдельно. Ожидается отказ 1142:
-- UPDATE command denied to user 'p5_lab05_reader'@'172.18.0.1' for table 'games'
-- UPDATE p5_lab05_work.games SET result = result WHERE game_id = 1;

-- ---------- Блок C. Подключение: администратор ----------
-- REVOKE SELECT ON p5_lab05_work.games FROM 'p5_lab05_reader'@'172.18.0.1';
-- SHOW GRANTS FOR 'p5_lab05_reader'@'172.18.0.1';
-- Ожидание: остался только GRANT USAGE ON *.*. Права на games больше нет.

-- ---------- Блок D. Новое подключение: p5_lab05_reader, после REVOKE ----------
-- Переподключиться, не использовать старую сессию.
-- SELECT CURRENT_USER();
-- Следующую команду выполнить отдельно. Ожидается отказ 1142:
-- SELECT command denied to user 'p5_lab05_reader'@'172.18.0.1' for table 'games'
-- SELECT game_id FROM p5_lab05_work.games WHERE game_id = 1;

-- ---------- Блок E. Подключение: администратор, когда проверка закончена ----------
-- DROP USER IF EXISTS 'p5_lab05_reader'@'172.18.0.1';


-- ============================================
-- Выводы
-- Целостность: партии без соперника не найдены, ссылку держит внешний ключ.
-- Он не проверяет, верно ли записан результат партии.
-- Индекс (opponent_id, game_date) совпадает с фильтром запроса.
-- На маленькой таблице план может не измениться. Строки до и после индекса совпадают.
-- Инцидент: оба изменения зафиксированы. Из снимка возвращён только рейтинг партии 2.
-- Часы партии 1 остались 100. Копирование всей таблицы стёрло бы эту законную правку.
-- Права: отдельный аккаунт получает SELECT на одну таблицу.
-- UPDATE отклоняется сразу. После REVOKE отклоняется и SELECT. Затем аккаунт удаляется.
-- ============================================
