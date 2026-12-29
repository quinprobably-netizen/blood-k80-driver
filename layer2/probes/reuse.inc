
// Appended to queue/session.blood in the isolated lab build only. Two
// fixed launches. Any error goes directly to process exit, with no retry.
pub fn reuse_lab(patience: u64, rebind: bool) -> Vec<u8> needs { Kernel } fails { Stopped } {
    let host = submission.Host.new()
    let s = Session.probe(patience)
    s.open(mut host, 0, 1)?
    let .Some(d) = s.driver else { fail .Over }
    let .Some(owner) = s.owner else { fail .Over }
    let held: Vec<Held> = []
    let ticket: Option<submission.Ticket> = .None
    let .Some(a) = submission.fixture("offset", 257) else { fail .Host(.WrongSource) }
    let one = submission.expected("offset", a)
    let first = s.attempt(mut host, d, owner, move a, mut held, mut ticket)?
    if first.bytes != one || s.fence_words[0] != 1 || !s.quiet(d, held)? { fail .Visibility }
    let plan = host.plan_of(first.ticket) catch { why => fail .Host(why) }
    let blocks = plan.blocks.clone()
    host.release(first.ticket) catch { why => fail .Host(why) }
    let .Some(b) = submission.fixture("offset", 257) else { fail .Host(.WrongSource) }
    b.q = [((i * 31 + 91) % 256).to_u8() for i in 0..257]
    b.x = [10000.0 + i.to_f32() for i in 0..257]
    b.scale = 0.25
    let two = submission.expected("offset", b)
    ticket = .None
    let second = if rebind {
        s.give_back(d, held)
        if s.over { fail .Over }
        held.clear()
        s.next = FIRST_AT
        s.attempt(mut host, d, owner, move b, mut held, mut ticket)?
    } else {
        b.blocks = blocks.clone()
        b.units = s.units
        s.execute(mut host, d, owner, move b, held, mut ticket)?
    }
    if second.bytes != two || s.fence_words[0] != 2 || !s.quiet(d, held)? { fail .Visibility }
    let next = host.plan_of(second.ticket) catch { why => fail .Host(why) }
    for (role, old) in blocks.all() {
        let now = next.blocks.of(role)
        if old.at != now.at || old.bytes != now.bytes || (old.backing != now.backing) != rebind { fail .Host(.WrongSource) }
    }
    host.release(second.ticket) catch { why => fail .Host(why) }
    s.give_back(d, held)
    s.close(mut host)?
    second.bytes.clone()
}
