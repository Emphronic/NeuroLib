//! Safe **textual parser** `&str -> Expr`.
//!
//! Brian2/GeNN-style `dv/dt = v - v^3/3 - w + I`, **without** executing arbitrary
//! strings: output is an [`Expr`] tree that is then *validated* (`Expr::validate`,
//! `NeuronIR::lower`). No code execution, no name injection; only the fixed
//! grammar below. (`Expr` itself is constructible without any text.)
//!
//! Grammar (precedence low→high):
//! `or` < `and` < `not` < comparison(`< <= > >= == !=`) < `+ -` < `* / %` < unary `-` < `^` (right-assoc) < atom.
//! Atoms: number, identifier, `prev(x)`, `t`, `dt`, `step`, `spike`, `param(...)`, `input(...)`, `event(...)`, `local(...)`,
//! `exp ln log sin cos tanh sigmoid sqrt abs min max clamp`, `if(cond,a,b)`, `name(args)` custom op, `(expr)`.
//! Params/inputs/state are plain identifiers (resolved+validated later); unknown names are rejected at validation.

use crate::expr::{CmpOp, Expr};

/// Parse error with byte position.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseError {
    /// Message.
    pub message: String,
    /// Byte offset.
    pub pos: usize,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at byte {}", self.message, self.pos)
    }
}
impl std::error::Error for ParseError {}

impl Expr {
    /// Parse a Brian2/GeNN-style expression into an [`Expr`] tree (safe; validated later).
    pub fn parse(s: &str) -> Result<Expr, ParseError> {
        let tokens = lex(s)?;
        let mut p = Parser { tokens, pos: 0 };
        let e = p.parse_or()?;
        if p.peek().kind != TokKind::End {
            return Err(ParseError { message: format!("trailing tokens near `{}`", p.tokens[p.pos].text), pos: p.tokens[p.pos].pos });
        }
        Ok(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Tok { kind: TokKind, text: String, pos: usize }

#[derive(Debug, Clone, PartialEq)]
enum TokKind { Num(f64), Ident, Str(String), Op, LParen, RParen, Comma, End }

fn lex(s: &str) -> Result<Vec<Tok>, ParseError> {
    let b = s.as_bytes();
    let mut i = 0; let mut out = Vec::new();
    while i < b.len() {
        let c = b[i] as char;
        if c.is_whitespace() { i += 1; continue; }
        // number
        if c.is_ascii_digit() || (c == '.' && i + 1 < b.len() && (b[i + 1] as char).is_ascii_digit()) {
            let start = i;
            while i < b.len() && ((b[i] as char).is_ascii_digit() || b[i] as char == '.') { i += 1; }
            // exponent
            if i < b.len() && (b[i] as char == 'e' || b[i] as char == 'E') {
                i += 1;
                if i < b.len() && (b[i] as char == '+' || b[i] as char == '-') { i += 1; }
                while i < b.len() && (b[i] as char).is_ascii_digit() { i += 1; }
            }
            let txt = &s[start..i];
            let v: f64 = txt.parse().map_err(|_| ParseError { message: format!("bad number `{txt}`"), pos: start })?;
            out.push(Tok { kind: TokKind::Num(v), text: txt.into(), pos: start });
            continue;
        }
        // identifier
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < b.len() && { let ch = b[i] as char; ch.is_alphanumeric() || ch == '_' } { i += 1; }
            out.push(Tok { kind: TokKind::Ident, text: s[start..i].into(), pos: start });
            continue;
        }
        // string literal (only meaningful as a custom-op argument; never executed)
        if c == '"' {
            let start = i;
            i += 1;
            let mut val = String::new();
            let mut closed = false;
            while i < b.len() {
                let ch = b[i] as char;
                if ch == '\\' && i + 1 < b.len() {
                    // minimal escapes: \" \\ \n \t; anything else is taken literally
                    let n = b[i + 1] as char;
                    val.push(match n { 'n' => '\n', 't' => '\t', other => other });
                    i += 2;
                } else if ch == '"' {
                    closed = true;
                    i += 1;
                    break;
                } else {
                    val.push(ch);
                    i += 1;
                }
            }
            if !closed {
                return Err(ParseError { message: "unterminated string literal".into(), pos: start });
            }
            out.push(Tok { kind: TokKind::Str(val), text: s[start..i].into(), pos: start });
            continue;
        }
        // operators
        let two = if i + 1 < b.len() { &s[i..i + 2] } else { "" };
        match two {
            "<=" | ">=" | "==" | "!=" | "||" | "&&" => { out.push(Tok { kind: TokKind::Op, text: two.into(), pos: i }); i += 2; continue; }
            _ => {}
        }
        match c {
            '(' => { out.push(Tok { kind: TokKind::LParen, text: "(".into(), pos: i }); i += 1; }
            ')' => { out.push(Tok { kind: TokKind::RParen, text: ")".into(), pos: i }); i += 1; }
            ',' => { out.push(Tok { kind: TokKind::Comma, text: ",".into(), pos: i }); i += 1; }
            '+' | '-' | '*' | '/' | '%' | '^' | '<' | '>' | '!' => { out.push(Tok { kind: TokKind::Op, text: c.to_string(), pos: i }); i += 1; }
            _ => return Err(ParseError { message: format!("unexpected char `{c}`"), pos: i }),
        }
    }
    out.push(Tok { kind: TokKind::End, text: String::new(), pos: s.len() });
    Ok(out)
}

struct Parser { tokens: Vec<Tok>, pos: usize }

impl Parser {
    fn peek(&self) -> &Tok { &self.tokens[self.pos] }
    fn next(&mut self) -> Tok { let t = self.tokens[self.pos].clone(); self.pos += 1; t }
    fn is_op(&self, op: &str) -> bool { self.peek().kind == TokKind::Op && self.peek().text == op }
    fn is_ident(&self, kw: &str) -> bool { self.peek().kind == TokKind::Ident && self.peek().text == kw }
    fn expect(&mut self, kind: TokKind, what: &str) -> Result<Tok, ParseError> {
        if self.peek().kind == kind { Ok(self.next()) } else { Err(ParseError { message: format!("expected {what}, got `{}`", self.peek().text), pos: self.peek().pos }) }
    }

    fn parse_or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.is_ident("or") || self.is_op("||") {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_not()?;
        while self.is_ident("and") || self.is_op("&&") {
            self.next();
            let rhs = self.parse_not()?;
            lhs = Expr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }
    fn parse_not(&mut self) -> Result<Expr, ParseError> {
        if self.is_ident("not") || self.is_op("!") {
            self.next();
            return Ok(Expr::Not(Box::new(self.parse_not()?)));
        }
        self.parse_cmp()
    }
    fn parse_cmp(&mut self) -> Result<Expr, ParseError> {
        let lhs = self.parse_add()?;
        let op = match self.peek().kind {
            TokKind::Op if matches!(self.peek().text.as_str(), "<" | "<=" | ">" | ">=" | "==" | "!=") => self.next().text,
            _ => return Ok(lhs),
        };
        let rhs = self.parse_add()?;
        let op = match op.as_str() { "<" => CmpOp::Lt, "<=" => CmpOp::Le, ">" => CmpOp::Gt, ">=" => CmpOp::Ge, "==" => CmpOp::Eq, _ => CmpOp::Ne };
        Ok(Expr::Cmp(op, Box::new(lhs), Box::new(rhs)))
    }
    fn parse_add(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_mul()?;
        while self.is_op("+") || self.is_op("-") {
            let op = self.next().text;
            let rhs = self.parse_mul()?;
            lhs = if op == "+" { Expr::Add(Box::new(lhs), Box::new(rhs)) } else { Expr::Sub(Box::new(lhs), Box::new(rhs)) };
        }
        Ok(lhs)
    }
    fn parse_mul(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.parse_unary()?;
        while self.is_op("*") || self.is_op("/") || self.is_op("%") {
            let op = self.next().text;
            let rhs = self.parse_unary()?;
            lhs = match op.as_str() { "*" => Expr::Mul(Box::new(lhs), Box::new(rhs)), "/" => Expr::Div(Box::new(lhs), Box::new(rhs)), _ => Expr::Rem(Box::new(lhs), Box::new(rhs)) };
        }
        Ok(lhs)
    }
    fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        if self.is_op("-") { self.next(); return Ok(Expr::Neg(Box::new(self.parse_unary()?))); }
        if self.is_op("+") { self.next(); return self.parse_unary(); }
        self.parse_pow()
    }
    fn parse_pow(&mut self) -> Result<Expr, ParseError> {
        let base = self.parse_atom()?;
        if self.is_op("^") {
            self.next();
            let exp = self.parse_unary()?; // right-assoc; also allows unary
            return Ok(Expr::Pow(Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }
    fn parse_atom(&mut self) -> Result<Expr, ParseError> {
        let t = self.peek().clone();
        match t.kind {
            TokKind::Num(v) => { self.next(); Ok(Expr::Const(v)) }
            // String literal: carried as a `Var` name; only meaningful as a
            // custom-op argument and rejected by validation in numeric positions.
            TokKind::Str(v) => { self.next(); Ok(Expr::Var(v)) }
            TokKind::LParen => { self.next(); let e = self.parse_or()?; self.expect(TokKind::RParen, "`)`")?; Ok(e) }
            TokKind::Ident => {
                self.next();
                let name = t.text;
                // function call?
                if self.peek().kind == TokKind::LParen {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek().kind != TokKind::RParen {
                        loop {
                            args.push(self.parse_or()?);
                            if self.peek().kind == TokKind::Comma { self.next(); } else { break; }
                        }
                    }
                    self.expect(TokKind::RParen, "`)`")?;
                    return self.build_call(&name, args, t.pos);
                }
                // keywords
                match name.as_str() {
                    "t" | "time" => Ok(Expr::Time),
                    "dt" => Ok(Expr::Dt),
                    "step" => Ok(Expr::Step),
                    "spike" => Ok(Expr::Spike),
                    "true" => Ok(Expr::Const(1.0)),
                    "false" => Ok(Expr::Const(0.0)),
                    "pi" => Ok(Expr::Const(std::f64::consts::PI)),
                    "e" => Ok(Expr::Const(std::f64::consts::E)),
                    _ => Ok(Expr::Var(name)), // plain identifier -> state; validated later
                }
            }
            _ => Err(ParseError { message: format!("unexpected `{}`", t.text), pos: t.pos }),
        }
    }

    fn build_call(&mut self, name: &str, args: Vec<Expr>, pos: usize) -> Result<Expr, ParseError> {
        let need = |n: usize| -> Result<(), ParseError> {
            if args.len() == n { Ok(()) } else { Err(ParseError { message: format!("`{name}` expects {n} args, got {}", args.len()), pos }) }
        };
        let b = |e: Expr| Box::new(e);
        match name {
            "prev" => { need(1)?; match &args[0] { Expr::Var(v) => Ok(Expr::PrevVar(v.clone())), _ => Err(ParseError { message: "`prev` expects an identifier".into(), pos }) } }
            "param" => { need(1)?; match &args[0] { Expr::Var(p) => Ok(Expr::Param(p.clone())), _ => Err(ParseError { message: "`param` expects an identifier".into(), pos }) } }
            "input" => { need(1)?; match &args[0] { Expr::Var(i) => Ok(Expr::Input(i.clone())), _ => Err(ParseError { message: "`input` expects an identifier".into(), pos }) } }
            "event" => { need(1)?; match &args[0] { Expr::Var(i) => Ok(Expr::EventInput(i.clone())), _ => Err(ParseError { message: "`event` expects an identifier".into(), pos }) } }
            "local" => { need(1)?; match &args[0] { Expr::Var(l) => Ok(Expr::Local(l.clone())), _ => Err(ParseError { message: "`local` expects an identifier".into(), pos }) } }
            "exp" => { need(1)?; Ok(Expr::Exp(b(args[0].clone()))) }
            "ln" | "log" => {
                if name == "ln" { need(1)?; Ok(Expr::Ln(b(args[0].clone()))) }
                else if args.len() == 1 { Ok(Expr::Ln(b(args[0].clone()))) } // log(x) natural; Brian2-ish
                else { need(2)?; Ok(Expr::Log { base: b(args[0].clone()), arg: b(args[1].clone()) }) }
            }
            "sin" => { need(1)?; Ok(Expr::Sin(b(args[0].clone()))) }
            "cos" => { need(1)?; Ok(Expr::Cos(b(args[0].clone()))) }
            "tanh" => { need(1)?; Ok(Expr::Tanh(b(args[0].clone()))) }
            "sigmoid" => { need(1)?; Ok(Expr::Sigmoid(b(args[0].clone()))) }
            "sqrt" => { need(1)?; Ok(Expr::Sqrt(b(args[0].clone()))) }
            "abs" => { need(1)?; Ok(Expr::Abs(b(args[0].clone()))) }
            "min" => { need(2)?; Ok(Expr::Min(b(args[0].clone()), b(args[1].clone()))) }
            "max" => { need(2)?; Ok(Expr::Max(b(args[0].clone()), b(args[1].clone()))) }
            "clamp" => { need(3)?; Ok(Expr::Clamp(b(args[0].clone()), b(args[1].clone()), b(args[2].clone()))) }
            "if" => { need(3)?; Ok(Expr::If(b(args[0].clone()), b(args[1].clone()), b(args[2].clone()))) }
            _ => Ok(Expr::Custom { name: name.to_string(), args }), // custom op; validated later vs OperatorRegistry
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_izhikevich_dv() {
        let e = Expr::parse("0.04*v^2 + 5*v + 140 - u + I").unwrap();
        let rendered = e.render();
        assert!(rendered.contains("0.04") && rendered.contains("v") && rendered.contains("140"));
        // `I` -> state; use `input(I)` for port
        let e2 = Expr::parse("0.04*v^2 + 5*v + 140 - u + input(I)").unwrap();
        assert!(e2.references().inputs.contains("I"));
    }

    #[test]
    fn precedence() {
        assert_eq!(Expr::parse("1 + 2 * 3").unwrap().simplify(), Expr::Const(7.0));
        assert_eq!(Expr::parse("(1 + 2) * 3").unwrap().simplify(), Expr::Const(9.0));
        assert_eq!(Expr::parse("2 ^ 3 ^ 2").unwrap().simplify(), Expr::Const(512.0)); // right-assoc
        assert_eq!(Expr::parse("-2 ^ 2").unwrap().simplify(), Expr::Const(-4.0)); // (-x) applied to pow result? unary binds looser than ^ -> -(2^2)
        assert_eq!(Expr::parse("2 * 3 + 4").unwrap().simplify(), Expr::Const(10.0));
    }
    #[test]
    fn logic_cmp() {
        assert_eq!(Expr::parse("v >= 1 and not (u == 0)").unwrap().infer_type(&crate::expr::Scope { states: &["v".into(), "u".into()], ..Default::default() }).unwrap(), crate::expr::ValueType::Bool);
        assert_eq!(Expr::parse("if(v > 0, v, 0)").unwrap().references().states.iter().cloned().collect::<Vec<_>>(), vec!["v".to_string()]);
    }
    #[test]
    fn no_arbitrary_execution() {
        // unknown identifier is a Var (validated later), not executed; unknown fn -> custom op (validated later)
        let e = Expr::parse("system(\"rm -rf\")").unwrap();
        match e { Expr::Custom { name, .. } => assert_eq!(name, "system"), _ => panic!() }
        // parse itself never runs anything
    }
    #[test]
    fn errors() {
        assert!(Expr::parse("1 +").is_err());
        assert!(Expr::parse("(1 + 2").is_err());
        assert!(Expr::parse("v @ 1").is_err());
        assert!(Expr::parse("min(1)").is_err());
    }
}
