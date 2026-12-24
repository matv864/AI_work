dump:
	read -p 'database name: ' databasename; \
	mysqldump \
	-uroot -p -h 127.0.0.1 \
	--single-transaction --no-tablespaces \
	--routines --events --triggers \
	--set-gtid-purged=OFF  \
	$$databasename \
	> "backup/my_dump_$$(date +%Y-%m-%d_%H-%M-%S).sql"


restore:
	read -p 'dump file name: ' dumpfilename; \
	read -p 'database name: ' databasename; \
	mysql -uroot -p -h 127.0.0.1 -e "DROP DATABASE IF EXISTS $$databasename; CREATE DATABASE $$databasename"; \
	echo $$dumpfilename $$databasename; \
	mysql -uroot -p -h 127.0.0.1 --default-character-set=utf8mb4 \
	$$databasename < backup/$$dumpfilename


setup-debian:
	apt update -y; \
	apt install -y curl nano make procps; \
	apt install -y mariadb-server mariadb-client galera-4; \
	mariadb-secure-installation; \



install-xtrabackup:
	apt update -y; \
	apt install -y curl lz4 zstd; \
	curl -O https://repo.percona.com/apt/percona-release_latest.generic_all.deb; \
	apt install -y gnupg2 lsb-release ./percona-release_latest.generic_all.deb; \
	apt update -y; \
	percona-release enable pxb-97-lts; \
	apt install -y percona-xtrabackup-97; \
	xtrabackup --version; \



dump-xtrabackup:
	mkdir -p /backup/xtrabackup; \
	chown mysql:mysql /backup; \
	xtrabackup --backup \
	--user=root \
	--password='root' \
	--target-dir=/backup/xtrabackup

prepare-xtrabackup:
	xtrabackup --prepare \
	--target-dir=/backup/xtrabackup/

restore-xtrabackup:
	/usr/sbin/mysqld stop; \
	find /var/lib/mysql -mindepth 1 -delete; \
	xtrabackup --copy-back --target-dir=/backup/xtrabackup/; \
# 	systemctl start mysql; \
	/usr/sbin/mysqld --user=app



# -> Filter: (g.player_rating < 1200)  (cost=0.46 rows=1) (actual time=0.0122..0.0148 rows=1 loops=1)
#     -> Covering index range scan on g using p_rat over (player_rating < 1200)  (cost=0.46 rows=1) (actual time=0.0107..0.0132 rows=1 loops=1)
