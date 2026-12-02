-- САМОСТОЯТЕЛЬНОЕ УЧЕБНОЕ ТРЕНИРОВОЧНОЕ SQL, НЕ ДОМАШНЯЯ РАБОТА НА СВОЕЙ БД.
-- Запустите 01_setup.sql один раз. Затем выполняйте ОПЫТЫ ПО ОДНОМУ, читая SELECT.
-- Результаты в методичке соответствуют именно этому порядку опытов.
USE p4_transactions_demo;

-- ===== ОПЫТ А: ROLLBACK — два изменения отменились =====
SELECT id,title,student_id FROM projects WHERE id=101; -- student_id=1: Аня
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id=101; -- 0
START TRANSACTION;
UPDATE projects SET student_id=2 WHERE id=101;
SELECT ROW_COUNT() AS changed_rows; -- должно быть 1, выполнить СРАЗУ после UPDATE
INSERT INTO project_events(project_id,event_type,comment_text)
 VALUES(101,'transfer','Пробная передача Борису');
SELECT id,title,student_id FROM projects WHERE id=101; -- 2: Борис (пока только внутри транзакции)
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id=101; -- 1
ROLLBACK;
SELECT id,title,student_id FROM projects WHERE id=101; -- снова 1
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id=101; -- снова 0

-- ===== ОПЫТ Б: COMMIT — оба изменения сохранились =====
START TRANSACTION;
UPDATE projects SET student_id=2 WHERE id=101;
SELECT ROW_COUNT() AS changed_rows; -- должно быть 1, выполнить СРАЗУ после UPDATE
INSERT INTO project_events(project_id,event_type,comment_text)
 VALUES(101,'transfer','Подтверждённая передача Борису');
COMMIT;
SELECT id,title,student_id FROM projects WHERE id=101; -- 2: Борис
SELECT COUNT(*) AS event_count FROM project_events WHERE project_id=101; -- 1

-- ===== ОПЫТ В: SAVEPOINT — отменяем только вторую правку =====
SELECT id,title,student_id FROM projects WHERE id=102; -- 2, Анализ погоды
START TRANSACTION;
UPDATE projects SET student_id=3 WHERE id=102;
SAVEPOINT before_title;
UPDATE projects SET title='ПРОБНЫЙ ЗАГОЛОВОК' WHERE id=102;
SELECT id,title,student_id FROM projects WHERE id=102; -- 3, ПРОБНЫЙ ЗАГОЛОВОК
ROLLBACK TO SAVEPOINT before_title;
SELECT id,title,student_id FROM projects WHERE id=102; -- 3, Анализ погоды (имя вернулось, новый владелец остался)
COMMIT;
SELECT id,title,student_id FROM projects WHERE id=102; -- 3, Анализ погоды

-- ===== ОПЫТ Г: вторая операция затронула 0 строк =====
-- В приложении оба обновления нужны вместе, но запись 999 отсутствует.
SELECT id,title,student_id FROM projects WHERE id=103; -- 3: Вера
START TRANSACTION;
UPDATE projects SET student_id=1 WHERE id=103;
SELECT ROW_COUNT() AS changed_rows; -- должно быть 1, выполнить СРАЗУ после UPDATE
UPDATE projects SET student_id=2 WHERE id=999;
SELECT ROW_COUNT() AS changed_rows; -- 0: это НЕ SQL-ошибка
-- Правило операции: две правки должны пройти вместе. Приложение выбирает ROLLBACK.
ROLLBACK;
SELECT id,title,student_id FROM projects WHERE id=103; -- 3: Вера, первая правка тоже отменена

-- ИТОГ ПОСЛЕ А–Г (в том же порядке):
SELECT id,title,student_id FROM projects ORDER BY id;
SELECT project_id,event_type,comment_text FROM project_events ORDER BY id;
-- 101 -> Борис; 102 -> Вера; 103 -> Вера; в журнале ровно 1 событие для 101.
