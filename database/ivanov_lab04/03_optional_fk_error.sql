-- ДОПОЛНИТЕЛЬНЫЙ опыт: специальная ошибка FOREIGN KEY.
-- Выполнить ОТДЕЛЬНО от 02 и ПО ШАГАМ после свежего 01_setup.sql.
-- Не нажимайте «Выполнить весь файл»: клиент может остановиться после ошибки.
USE p4_transactions_demo;
START TRANSACTION;
UPDATE projects SET student_id=2 WHERE id=101;
-- Следующая команда специально ошибочна: проекта 999 нет.
INSERT INTO project_events(project_id,event_type,comment_text)
 VALUES (999,'transfer','Несуществующий проект');
-- В MySQL при ошибке отдельного INSERT транзакция не обязана завершаться.
-- СЛЕДУЮЩЕЙ ОТДЕЛЬНОЙ командой выполните:
ROLLBACK;
SELECT student_id FROM projects WHERE id=101; -- 1
SELECT COUNT(*) FROM project_events; -- 0
