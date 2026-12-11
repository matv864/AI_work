-- MySQL 8.0.18+ / 8.4. Запускать один раз на локальном учебном сервере.
-- Если имя уже занято, остановитесь: выберите новое имя и замените его во всех примерах.
CREATE DATABASE p5_final_demo CHARACTER SET utf8mb4;
-- Выполните CREATE отдельно; если ошибка, не продолжайте.
USE p5_final_demo;
CREATE TABLE customers (
    customer_id INT PRIMARY KEY,
    name VARCHAR(80) NOT NULL
) ENGINE=InnoDB;
CREATE TABLE orders (
    order_id INT PRIMARY KEY,
    customer_id INT NOT NULL,
    order_date DATE NOT NULL,
    status VARCHAR(12) NOT NULL,
    amount DECIMAL(12,2) NOT NULL,
    CONSTRAINT fk_order_customer FOREIGN KEY (customer_id)
        REFERENCES customers(customer_id),
    CONSTRAINT chk_order_amount CHECK (amount > 0),
    CONSTRAINT chk_order_status CHECK (status IN ('paid','new'))
) ENGINE=InnoDB;
CREATE TABLE digits (n INT PRIMARY KEY);
INSERT INTO digits VALUES (0),(1),(2),(3),(4),(5),(6),(7),(8),(9);
INSERT INTO customers(customer_id,name)
SELECT a.n + 10*b.n + 1, CONCAT('Customer ',a.n+10*b.n+1)
FROM digits a CROSS JOIN digits b;
INSERT INTO orders VALUES
(1,1,'2026-01-01','paid',2500.00),
(2,2,'2026-01-02','new',1800.00);
INSERT INTO orders(order_id,customer_id,order_date,status,amount)
SELECT n+3, MOD(n,100)+1,
       DATE_ADD('2026-01-01', INTERVAL MOD(n,365) DAY),
       CASE WHEN MOD(n,3)=0 THEN 'paid' ELSE 'new' END,
       1000+MOD(n,900)
FROM (SELECT a.n+10*b.n+100*c.n+1000*d.n AS n
      FROM digits a CROSS JOIN digits b CROSS JOIN digits c CROSS JOIN digits d) s;
DROP TABLE digits;
SELECT COUNT(*) AS customers_count FROM customers;
SELECT COUNT(*) AS orders_count FROM orders;
SELECT order_id, amount FROM orders WHERE order_id IN (1,2) ORDER BY order_id;
