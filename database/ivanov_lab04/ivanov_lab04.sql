-- ============================================
-- ПРАКТИКА № 4
-- ФИО: Иванов Матвей, подгруппа 1
-- Проект: разбор собственных партий в домино
-- СУБД: MySQL 8 / InnoDB (на стенде SELECT VERSION() вернул 26.10.0)
-- Исходная схема семестра: p2_student_demo. Этот скрипт её не меняет.
-- ============================================
--
-- Как запускать в DBeaver
-- 1. Подключение администратора к учебному MySQL.
-- 2. Выключить Auto-commit в панели SQL-редактора.
--    Иначе клиент может зафиксировать каждый оператор отдельно, и ROLLBACK будет нечего отменять.
-- 3. Выделить весь файл и выполнить как скрипт (Execute SQL Script, Alt+X).
--    Повторный запуск безопасен: учебная схема и тестовая копия создаются заново.
--    Команды терминала mysqldump в редакторе SQL не выполняются. Они записаны ниже как комментарий.
--    Само восстановление для заданий 2–4 делает SQL: новая схема наполняется из p2_student_demo.


-- ============================================
-- Часть 1. Учебная база, не семестровый проект
-- Файл 01_setup.sql. Повторный запуск пересоздаёт только p4_transactions_demo.
-- ============================================

CREATE DATABASE IF NOT EXISTS p4_transactions_demo CHARACTER SET utf8mb4;
USE p4_transactions_demo;
SET SESSION autocommit = 1;

DROP TABLE IF EXISTS project_events;
DROP TABLE IF EXISTS projects;
DROP TABLE IF EXISTS students;

CREATE TABLE students (
    id INT PRIMARY KEY,
    name VARCHAR(100) NOT NULL
) ENGINE=InnoDB;

CREATE TABLE projects (
    id INT PRIMARY KEY,
    title VARCHAR(150) NOT NULL,
    student_id INT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students (id)
) ENGINE=InnoDB;

CREATE TABLE project_events (
    id INT PRIMARY KEY AUTO_INCREMENT,
    project_id INT NOT NULL,
    event_type VARCHAR(30) NOT NULL,
    comment_text VARCHAR(200) NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects (id)
) ENGINE=InnoDB;

INSERT INTO students VALUES (1, 'Аня'), (2, 'Борис'), (3, 'Вера');
INSERT INTO projects VALUES
    (101, 'Распознавание изображений', 1),
    (102, 'Анализ погоды', 2),
    (103, 'Классификация текстов', 3);

-- Ожидание: Аня, Борис, Вера. Проекты 101/102/103 у студентов 1/2/3. Журнал пуст.
SELECT * FROM students ORDER BY id;
SELECT * FROM projects ORDER BY id;
SELECT * FROM project_events ORDER BY id;


-- ============================================
-- Опыт А. ROLLBACK отменяет оба изменения
-- До: проект 101, student_id = 1, событий 0.
-- ============================================

SELECT id, title, student_id FROM projects WHERE id = 101;
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id = 101;

START TRANSACTION;
UPDATE projects SET student_id = 2 WHERE id = 101;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
INSERT INTO project_events (project_id, event_type, comment_text)
VALUES (101, 'transfer', 'Пробная передача Борису');
-- Внутри транзакции: student_id = 2, event_count = 1
SELECT id, title, student_id FROM projects WHERE id = 101;
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id = 101;
ROLLBACK;
-- После отката: student_id = 1, event_count = 0
SELECT id, title, student_id FROM projects WHERE id = 101;
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id = 101;


-- ============================================
-- Опыт Б. COMMIT сохраняет оба изменения
-- ============================================

START TRANSACTION;
UPDATE projects SET student_id = 2 WHERE id = 101;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
INSERT INTO project_events (project_id, event_type, comment_text)
VALUES (101, 'transfer', 'Подтверждённая передача Борису');
COMMIT;
-- После фиксации: student_id = 2, event_count = 1
SELECT id, title, student_id FROM projects WHERE id = 101;
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id = 101;


-- ============================================
-- Опыт В. SAVEPOINT отменяет только вторую правку
-- До: проект 102, student_id = 2, title = Анализ погоды.
-- ============================================

SELECT id, title, student_id FROM projects WHERE id = 102;

START TRANSACTION;
UPDATE projects SET student_id = 3 WHERE id = 102;
SAVEPOINT before_title;
UPDATE projects SET title = 'ПРОБНЫЙ ЗАГОЛОВОК' WHERE id = 102;
-- После двух правок: student_id = 3, title = ПРОБНЫЙ ЗАГОЛОВОК
SELECT id, title, student_id FROM projects WHERE id = 102;
ROLLBACK TO SAVEPOINT before_title;
-- После отката к точке: student_id = 3, title = Анализ погоды
SELECT id, title, student_id FROM projects WHERE id = 102;
COMMIT;
-- После фиксации то же: student_id = 3, title = Анализ погоды
SELECT id, title, student_id FROM projects WHERE id = 102;


-- ============================================
-- Опыт Г. Второй UPDATE меняет 0 строк, откатываем всё
-- До: проект 103, student_id = 3. Проекта 999 нет.
-- ============================================

SELECT id, title, student_id FROM projects WHERE id = 103;
SELECT COUNT(*) AS found FROM projects WHERE id = 999;

START TRANSACTION;
UPDATE projects SET student_id = 1 WHERE id = 103;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
UPDATE projects SET student_id = 2 WHERE id = 999;
-- Ожидание: 0. Это не ошибка синтаксиса.
SELECT ROW_COUNT() AS changed_rows;
-- Внутри, до отката: проект 103 уже у студента 1, но второй шаг пустой.
SELECT id, title, student_id FROM projects WHERE id = 103;
ROLLBACK;
-- После отката: student_id = 3
SELECT id, title, student_id FROM projects WHERE id = 103;

-- Итог А–Г: 101 Борис, 102 Вера, 103 Вера, в журнале одна передача проекта 101.
SELECT id, title, student_id FROM projects ORDER BY id;
SELECT project_id, event_type, comment_text FROM project_events ORDER BY id;


-- ============================================
-- Задание 1. Копия своей базы и восстановление в новую схему
-- Исходная p2_student_demo только читается.
-- ============================================
--
-- Логический дамп уже снят в терминале, не в SQL-редакторе:
--   docker exec mysql mysqldump -uroot -p --single-transaction --no-tablespaces
--     --routines --events --triggers --set-gtid-purged=OFF
--     --default-character-set=utf8mb4 p2_student_demo
-- Файл: ivanov_lab04/backup/p2_student_demo_20261202.sql (10556 байт).
-- Вторая копия того же размера: ~/backups/p2_student_demo_20261202.sql.
-- В дампе нет CREATE DATABASE и нет USE исходной схемы.
-- Пароль в этот файл не входит.
--
-- Ниже то же восстановление средствами SQL, чтобы скрипт целиком шёл в DBeaver.
-- Новая пустая схема, затем структура (LIKE копирует столбцы и индексы, но не внешние ключи)
-- и строки из исходной базы. Ключи добавляются отдельно.
-- Ожидание до правок заданий 2–4: те же 7 таблиц и те же числа строк, что у источника.
-- Хранимых процедур, функций, триггеров и событий в проекте нет.

DROP DATABASE IF EXISTS p2_student_demo_restore;
CREATE DATABASE p2_student_demo_restore
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_0900_ai_ci;
USE p2_student_demo_restore;

CREATE TABLE players LIKE p2_student_demo.players;
CREATE TABLE opponents LIKE p2_student_demo.opponents;
CREATE TABLE starts LIKE p2_student_demo.starts;
INSERT INTO players SELECT * FROM p2_student_demo.players;
INSERT INTO opponents SELECT * FROM p2_student_demo.opponents;
INSERT INTO starts SELECT * FROM p2_student_demo.starts;

CREATE TABLE games LIKE p2_student_demo.games;
CREATE TABLE opponent_club LIKE p2_student_demo.opponent_club;
CREATE TABLE opponent_comment LIKE p2_student_demo.opponent_comment;
CREATE TABLE player_opponents LIKE p2_student_demo.player_opponents;
INSERT INTO games SELECT * FROM p2_student_demo.games;
INSERT INTO opponent_club SELECT * FROM p2_student_demo.opponent_club;
INSERT INTO opponent_comment SELECT * FROM p2_student_demo.opponent_comment;
INSERT INTO player_opponents SELECT * FROM p2_student_demo.player_opponents;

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

-- Список таблиц совпадает: games, opponent_club, opponent_comment, opponents,
-- player_opponents, players, starts.
SHOW FULL TABLES FROM p2_student_demo;
SHOW FULL TABLES FROM p2_student_demo_restore;

-- Ожидание same = 1 по всем семи таблицам.
-- games 25, opponent_club 4, opponent_comment 4, opponents 6,
-- player_opponents 6, players 1, starts 6.
SELECT table_name,
       SUM(CASE WHEN schema_name = 'p2_student_demo' THEN n END) AS source_rows,
       SUM(CASE WHEN schema_name = 'p2_student_demo_restore' THEN n END) AS restore_rows
FROM (
    SELECT 'p2_student_demo' AS schema_name, 'players' AS table_name, COUNT(*) AS n FROM p2_student_demo.players
    UNION ALL SELECT 'p2_student_demo_restore', 'players', COUNT(*) FROM p2_student_demo_restore.players
    UNION ALL SELECT 'p2_student_demo', 'opponents', COUNT(*) FROM p2_student_demo.opponents
    UNION ALL SELECT 'p2_student_demo_restore', 'opponents', COUNT(*) FROM p2_student_demo_restore.opponents
    UNION ALL SELECT 'p2_student_demo', 'starts', COUNT(*) FROM p2_student_demo.starts
    UNION ALL SELECT 'p2_student_demo_restore', 'starts', COUNT(*) FROM p2_student_demo_restore.starts
    UNION ALL SELECT 'p2_student_demo', 'games', COUNT(*) FROM p2_student_demo.games
    UNION ALL SELECT 'p2_student_demo_restore', 'games', COUNT(*) FROM p2_student_demo_restore.games
    UNION ALL SELECT 'p2_student_demo', 'opponent_club', COUNT(*) FROM p2_student_demo.opponent_club
    UNION ALL SELECT 'p2_student_demo_restore', 'opponent_club', COUNT(*) FROM p2_student_demo_restore.opponent_club
    UNION ALL SELECT 'p2_student_demo', 'opponent_comment', COUNT(*) FROM p2_student_demo.opponent_comment
    UNION ALL SELECT 'p2_student_demo_restore', 'opponent_comment', COUNT(*) FROM p2_student_demo_restore.opponent_comment
    UNION ALL SELECT 'p2_student_demo', 'player_opponents', COUNT(*) FROM p2_student_demo.player_opponents
    UNION ALL SELECT 'p2_student_demo_restore', 'player_opponents', COUNT(*) FROM p2_student_demo_restore.player_opponents
) AS counts
GROUP BY table_name
ORDER BY table_name;

-- Ключевые партии до заданий. Ожидание: пары строк совпадают.
-- 1 loss 2026-09-02, круг 18. 11 loss 2026-09-18, круг 22. 16 draw 2026-09-26, круг 33.
SELECT 'p2_student_demo' AS schema_name, game_id, opponent_id, result, game_date, first_mistake_round
FROM p2_student_demo.games
WHERE game_id IN (1, 11, 16)
UNION ALL
SELECT 'p2_student_demo_restore', game_id, opponent_id, result, game_date, first_mistake_round
FROM p2_student_demo_restore.games
WHERE game_id IN (1, 11, 16)
ORDER BY game_id, schema_name;

SELECT ROUTINE_SCHEMA, ROUTINE_NAME, ROUTINE_TYPE
FROM information_schema.ROUTINES
WHERE ROUTINE_SCHEMA IN ('p2_student_demo', 'p2_student_demo_restore');

SELECT TRIGGER_SCHEMA, TRIGGER_NAME
FROM information_schema.TRIGGERS
WHERE TRIGGER_SCHEMA IN ('p2_student_demo', 'p2_student_demo_restore');

SELECT EVENT_SCHEMA, EVENT_NAME
FROM information_schema.EVENTS
WHERE EVENT_SCHEMA IN ('p2_student_demo', 'p2_student_demo_restore');


-- ============================================
-- Задание 2. Две связанные правки: сначала откат, потом фиксация
-- Схема: p2_student_demo_restore. Подключение: администратор.
--
-- Операция одна: в разборе партии 1 записать ничью и поправить комментарий
-- к тому же сопернику. Половину оставлять нельзя. Комментарий говорит,
-- что в клубе на дубле-шесть бывает ничья, а не только проигрыш.
-- Если сохранить только его, партия 1 всё ещё loss, и текст спорит с фактом.
-- Если сохранить только result, комментарий по-прежнему говорит,
-- что этому сопернику в клубе чаще проигрываю, хотя учтённая партия уже ничья.
-- ============================================

USE p2_student_demo_restore;

-- До: партия 1, result = loss. Комментарий соперника 1 про частые проигрыши в клубе.
SELECT game_id, opponent_id, result, game_date FROM games WHERE game_id = 1;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 1;

START TRANSACTION;
UPDATE games SET result = 'draw' WHERE game_id = 1;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
UPDATE opponent_comment
SET comment = 'На дубле-шесть в клубе бывает ничья, не только проигрыш'
WHERE opponent_id = 1;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
-- Внутри: result = draw, комментарий уже новый.
SELECT game_id, result FROM games WHERE game_id = 1;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 1;
ROLLBACK;
-- После отката оба значения исходные: loss и старый комментарий.
SELECT game_id, result FROM games WHERE game_id = 1;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 1;

START TRANSACTION;
UPDATE games SET result = 'draw' WHERE game_id = 1;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
UPDATE opponent_comment
SET comment = 'На дубле-шесть в клубе бывает ничья, не только проигрыш'
WHERE opponent_id = 1;
-- Ожидание: 1
SELECT ROW_COUNT() AS changed_rows;
COMMIT;
-- После фиксации: draw и новый комментарий. Откатом этой транзакции их уже не вернуть.
SELECT game_id, result FROM games WHERE game_id = 1;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 1;


-- ============================================
-- Задание 3. SAVEPOINT
-- Первая правка: круг первой ошибки партии 16, 33 -> 32. Её нужно сохранить.
-- Вторая, пробная: комментарий соперника 2. Её нужно отменить.
-- ============================================

-- До: first_mistake_round = 33. Комментарий соперника 2 про ровную игру.
SELECT game_id, opponent_id, first_mistake_round FROM games WHERE game_id = 16;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 2;

START TRANSACTION;
UPDATE games SET first_mistake_round = 32 WHERE game_id = 16;
SAVEPOINT before_comment;
UPDATE opponent_comment SET comment = 'ПРОБНЫЙ ТЕКСТ' WHERE opponent_id = 2;
-- После двух правок: круг 32, комментарий = ПРОБНЫЙ ТЕКСТ.
SELECT game_id, first_mistake_round FROM games WHERE game_id = 16;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 2;
ROLLBACK TO SAVEPOINT before_comment;
-- После отката к точке: круг 32, комментарий снова исходный.
SELECT game_id, first_mistake_round FROM games WHERE game_id = 16;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 2;
COMMIT;
-- После фиксации то же самое.
SELECT game_id, first_mistake_round FROM games WHERE game_id = 16;
SELECT opponent_id, comment FROM opponent_comment WHERE opponent_id = 2;


-- ============================================
-- Задание 4. Второй шаг меняет 0 строк
-- Партия 11 есть, result = loss. Партии 999 нет: это проверено SELECT до транзакции.
-- ============================================

SELECT game_id, result FROM games WHERE game_id = 11;
SELECT COUNT(*) AS found FROM games WHERE game_id = 999;

START TRANSACTION;
UPDATE games SET result = 'draw' WHERE game_id = 11;
-- Ожидание: 1. Внутри партия 11 уже draw.
SELECT ROW_COUNT() AS changed_rows;
UPDATE games SET result = 'win' WHERE game_id = 999;
-- Ожидание: 0
SELECT ROW_COUNT() AS changed_rows;
SELECT game_id, result FROM games WHERE game_id = 11;
ROLLBACK;
-- После отката партия 11 снова loss.
SELECT game_id, result FROM games WHERE game_id = 11;


-- ============================================
-- Исходная схема не изменилась. Отличия только в тестовой копии.
-- Источник: партия 1 loss / круг 18, партия 11 loss / круг 22, партия 16 draw / круг 33.
-- Копия: партия 1 draw / круг 18, партия 11 loss / круг 22, партия 16 draw / круг 32.
-- Комментарий соперника 1 в копии новый, соперника 2 в обеих схемах исходный.
-- ============================================

SELECT game_id, result, first_mistake_round
FROM p2_student_demo.games
WHERE game_id IN (1, 11, 16)
ORDER BY game_id;

SELECT opponent_id, comment
FROM p2_student_demo.opponent_comment
WHERE opponent_id IN (1, 2)
ORDER BY opponent_id;

SELECT game_id, result, first_mistake_round
FROM p2_student_demo_restore.games
WHERE game_id IN (1, 11, 16)
ORDER BY game_id;

SELECT opponent_id, comment
FROM p2_student_demo_restore.opponent_comment
WHERE opponent_id IN (1, 2)
ORDER BY opponent_id;


-- ============================================
-- Выводы
-- Атомарность: смена результата партии 1 и комментарий к сопернику описывают один вывод.
-- Если записать только половину, разбор противоречит сам себе. ROLLBACK возвращает оба поля,
-- COMMIT оставляет оба. Это A из ACID.
-- C: внешние ключи копии не дают сослаться на отсутствующего соперника.
-- Сами по себе они не проверяют, что ничья в комментарии совпала с result. Это проверяет сценарий.
-- I: пока транзакция не зафиксирована, другая сессия при REPEATABLE READ не обязана видеть черновик.
-- D: после COMMIT правки остаются в базе. Откат уже не поможет, нужна копия, как в задании 1.
-- COMMIT фиксирует текущую транзакцию. ROLLBACK отменяет её целиком, не последнюю команду.
-- SAVEPOINT отмечает место внутри ещё открытой транзакции. Сам по себе ничего не сохраняет.
-- ROW_COUNT() нужен сразу после UPDATE: ноль строк — это не ошибка синтаксиса,
-- но задуманный шаг не выполнен, поэтому вся транзакция откатывается.
-- Две копии на одном диске (папка проекта и домашний каталог) не спасают, если диск умрёт,
-- ноутбук потеряют или обе копии сотрёт одна и та же ошибка. Нужна копия на другом носителе.
-- ============================================
