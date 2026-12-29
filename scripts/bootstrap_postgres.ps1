[CmdletBinding()]
param(
    [string]$Psql = "C:\Program Files\PostgreSQL\19\bin\psql.exe",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 5432,
    [string]$AdminUser = "postgres",
    [string]$DatabaseName = "competitive_intelligence",
    [string]$AppRole = "competitive_intel_app",
    [switch]$CreateAdminLogin,
    [switch]$CreateReviewerLogin
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Test-Path $Psql)) {
    throw "psql.exe was not found at '$Psql'. Pass -Psql with the PostgreSQL bin path."
}
if ($DatabaseName -notmatch '^[A-Za-z_][A-Za-z0-9_$]*$') {
    throw "DatabaseName contains unsupported characters."
}
if ($AppRole -notmatch '^[A-Za-z_][A-Za-z0-9_$]*$') {
    throw "AppRole contains unsupported characters."
}

function Convert-SecureStringToPlainText([SecureString]$Secure) {
    $ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($Secure)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
    }
}

function Escape-SqlLiteral([string]$Value) {
    return $Value.Replace("'", "''")
}

$adminPassword = Read-Host "PostgreSQL $AdminUser password" -AsSecureString
$env:PGPASSWORD = Convert-SecureStringToPlainText $adminPassword

$appPassword = Read-Host "Password for application role '$AppRole'" -AsSecureString
$appPasswordPlain = Convert-SecureStringToPlainText $appPassword
$appPasswordLiteral = Escape-SqlLiteral $appPasswordPlain

$baseArgs = @("-h", $HostName, "-p", $Port.ToString(), "-U", $AdminUser, "-d", "postgres", "-v", "ON_ERROR_STOP=1")

$roleExists = & $Psql @baseArgs -tAc "SELECT 1 FROM pg_roles WHERE rolname = '$($AppRole.Replace("'", "''"))'"
if ($roleExists -eq "1") {
    & $Psql @baseArgs -c "ALTER ROLE `"$AppRole`" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT PASSWORD '$appPasswordLiteral'"
}
else {
    & $Psql @baseArgs -c "CREATE ROLE `"$AppRole`" WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT PASSWORD '$appPasswordLiteral'"
}

$databaseExists = & $Psql @baseArgs -tAc "SELECT 1 FROM pg_database WHERE datname = '$($DatabaseName.Replace("'", "''"))'"
if ($databaseExists -ne "1") {
    & $Psql @baseArgs -c "CREATE DATABASE `"$DatabaseName`" OWNER `"$AppRole`""
}

& $Psql @baseArgs -d $DatabaseName -c "CREATE EXTENSION IF NOT EXISTS vector"
& $Psql @baseArgs -d $DatabaseName -f (Join-Path $PSScriptRoot "..\migrations\postgresql\001_initial_schema.sql")
& $Psql @baseArgs -d $DatabaseName -f (Join-Path $PSScriptRoot "..\migrations\postgresql\002_pgvector.sql")
& $Psql @baseArgs -d $DatabaseName -f (Join-Path $PSScriptRoot "postgresql_grants.sql")
& $Psql @baseArgs -d $DatabaseName -c "GRANT ci_app TO `"$AppRole`""

if ($CreateReviewerLogin) {
    $reviewerPassword = Read-Host "Password for login role 'ci_reviewer_login'" -AsSecureString
    $reviewerPlain = Convert-SecureStringToPlainText $reviewerPassword
    $reviewerLiteral = Escape-SqlLiteral $reviewerPlain
    & $Psql @baseArgs -d $DatabaseName -c "CREATE ROLE ci_reviewer_login LOGIN PASSWORD '$reviewerLiteral' NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT"
    & $Psql @baseArgs -d $DatabaseName -c "GRANT ci_reviewer TO ci_reviewer_login"
}

if ($CreateAdminLogin) {
    $ciAdminPassword = Read-Host "Password for login role 'ci_admin_login'" -AsSecureString
    $ciAdminPlain = Convert-SecureStringToPlainText $ciAdminPassword
    $ciAdminLiteral = Escape-SqlLiteral $ciAdminPlain
    & $Psql @baseArgs -d $DatabaseName -c "CREATE ROLE ci_admin_login LOGIN PASSWORD '$ciAdminLiteral' NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT"
    & $Psql @baseArgs -d $DatabaseName -c "GRANT ci_admin TO ci_admin_login"
}

Write-Host "PostgreSQL database '$DatabaseName' and role '$AppRole' were initialized."
Write-Host "Store the application password only in the .env DSN."
Write-Host "Next run: uv run --env-file .env python -m pythonproject init"
