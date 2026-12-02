-- ДВА НЕЗАВИСИМЫХ соединения MySQL, запуск ПО ШАГАМ.
-- В demo после 01_setup; в одном соединении выбрать 04, в другом 05.
USE p4_transactions_demo;
SELECT CONNECTION_ID() AS A_connection; -- должен отличаться от Б
START TRANSACTION;
SELECT id,student_id FROM projects WHERE id=103 FOR UPDATE;
-- ПЕРЕЙТИ в сессию Б, выполнить её UPDATE: Б будет ждать.
-- Затем ВЕРНУТЬСЯ в А и выполнить:
ROLLBACK; -- освободить строку
