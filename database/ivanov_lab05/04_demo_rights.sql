-- Выполнять по отдельным блокам, не целиком! Сменить пароль на локальный, не сдавать его.
-- A. Администратор:
CREATE USER 'p5_reader_demo'@'localhost'
IDENTIFIED BY 'Replace_With_Local_Secret_9!';
GRANT SELECT ON p5_final_demo.orders
TO 'p5_reader_demo'@'localhost';
GRANT SELECT ON p5_final_demo.customers
TO 'p5_reader_demo'@'localhost';
SHOW GRANTS FOR 'p5_reader_demo'@'localhost';
-- B. Новое подключение p5_reader_demo, проверить команды по одной:
SELECT CURRENT_USER();
SELECT order_id, amount FROM p5_final_demo.orders
WHERE order_id = 1;
-- Следующую команду выполнить отдельно: ожидается отказ.
UPDATE p5_final_demo.orders SET amount = amount
WHERE order_id = 1;
-- C. Администратор:
REVOKE SELECT ON p5_final_demo.orders
FROM 'p5_reader_demo'@'localhost';
SHOW GRANTS FOR 'p5_reader_demo'@'localhost';
-- D. Новое подключение p5_reader_demo после отзыва, по одной команде:
SELECT CURRENT_USER();
-- Отдельно: SELECT должен быть запрещён.
SELECT order_id FROM p5_final_demo.orders WHERE order_id = 1;
-- Отдельно: SELECT должен быть разрешён.
SELECT customer_id FROM p5_final_demo.customers
WHERE customer_id = 1;
-- E. Администратор, если аккаунт создан только для опыта:
-- DROP USER 'p5_reader_demo'@'localhost';
